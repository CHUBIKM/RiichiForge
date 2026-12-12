"""Spawned native environments, file-backed shared slots and batched inference.

Supports both legacy single-slot protocol (RESET/DECISION/ACTION/DONE) and
multi-env batched backfill protocol (STEP_BATCH/BATCH) where each worker hosts
multiple concurrent MatchEnv instances and immediately backfills finished tables.
Only control metadata / final summaries go through pipes. Large state arrays use
shared mappings. The inference callback MUST snapshot data before returning.
"""

from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import math
from numbers import Integral
from pathlib import Path
import tempfile
import time
import traceback

import numpy as np

from .env import MatchEnv

MAX_CANDIDATES = 48
_LAYOUT = {'observation': ((34, 64), np.float32),
           'candidates': ((MAX_CANDIDATES, 47), np.float32),
           'context': ((16,), np.float32), 'oracle': ((16, 34), np.float32),
           'analysis': ((34, 2), np.float32)}


@dataclass
class SamplingRequest:
    job_id: int
    seat: int
    observation: np.ndarray
    candidates: np.ndarray
    context: np.ndarray
    hand_number: int
    oracle: np.ndarray | None = None
    analysis: np.ndarray | None = None


def _open_slot(directory, slot_key, create=False):
    return {name: np.memmap(Path(directory) / f'{slot_key}_{name}.bin',
                           mode='w+' if create else 'r+', dtype=dtype, shape=shape)
            for name, (shape, dtype) in _LAYOUT.items()}


def _close_slot(slot):
    for array in slot.values():
        array._mmap.close()


def _read_oracle(env, seat, out=None):
    # No training extension import at all when oracle collection is disabled.
    from .training_env import read_oracle
    return read_oracle(env, seat, out)


def _worker_main(directory, index, envs_per_worker, commands, responses):
    slots = []
    try:
        slots = [_open_slot(directory, f'{index}_{local}') for local in range(envs_per_worker)]
        envs = [None] * envs_per_worker
        job_ids = [None] * envs_per_worker
        seqs = [0] * envs_per_worker
        opts = [None] * envs_per_worker
        learner_seats = [None] * envs_per_worker

        while True:
            message = commands.recv()
            kind = message[0]
            if kind == 'STOP':
                return

            if kind == 'STEP_BATCH':
                _, new_jobs, actions = message
                for local, job_id, seq, action_index in actions:
                    env = envs[local]
                    if env is None or job_ids[local] != job_id or seqs[local] != seq:
                        raise RuntimeError('stale or invalid ACTION token')
                    env.step(action_index)
                for local, job, options in new_jobs:
                    if envs[local] is not None:
                        raise RuntimeError('attempted to overwrite active worker slot')
                    compute_analysis = options.get('compute_analysis', True)
                    slot = slots[local]
                    envs[local] = MatchEnv(
                        seed=job['seed'], dealer=job['dealer'],
                        three_player=options['three_player'], lookahead=options['lookahead'],
                        max_hands=options['max_hands'], observation_buffer=slot['observation'],
                        copy_observation=False, analysis_buffer=slot['analysis'],
                        compute_analysis=compute_analysis,
                        defer_lookahead=options.get('defer_lookahead', False),
                    )
                    job_ids[local] = job['job_id']
                    seqs[local] = 0
                    opts[local] = options
                    learner_seats[local] = job.get('learner_seat')

                decisions = []
                dones = []
                for local in range(envs_per_worker):
                    env = envs[local]
                    if env is None:
                        continue
                    decision = env.next_decision()
                    if decision is None:
                        dones.append((local, job_ids[local], env.summary()))
                        envs[local] = None
                        job_ids[local] = None
                        seqs[local] = 0
                        opts[local] = None
                        learner_seats[local] = None
                        continue
                    seqs[local] += 1
                    size = len(decision.candidates)
                    if not 1 <= size <= MAX_CANDIDATES:
                        raise RuntimeError('candidate count exceeds shared slot capacity')
                    slot = slots[local]
                    slot['candidates'][:size] = decision.candidates
                    slot['context'][:] = decision.context
                    options = opts[local]
                    lseat = learner_seats[local]
                    has_oracle = options['oracle'] and (decision.seat if lseat is None else lseat) == decision.seat
                    if has_oracle:
                        _read_oracle(env, decision.seat, slot['oracle'])
                    decisions.append((local, job_ids[local], seqs[local], decision.seat,
                                      size, decision.hand_number, has_oracle))
                responses.send(('BATCH', decisions, dones))
                continue

            # Legacy single-slot protocol kept for direct unit-test compatibility.
            if kind != 'RESET':
                raise RuntimeError('worker expected RESET or STEP_BATCH')
            _, job, options = message
            compute_analysis = options.get('compute_analysis', True)
            slot = slots[0]
            env = MatchEnv(seed=job['seed'], dealer=job['dealer'],
                           three_player=options['three_player'], lookahead=options['lookahead'],
                           max_hands=options['max_hands'], observation_buffer=slot['observation'],
                           copy_observation=False, analysis_buffer=slot['analysis'],
                           compute_analysis=compute_analysis,
                           defer_lookahead=options.get('defer_lookahead', False))
            sequence = 0
            while (decision := env.next_decision()) is not None:
                sequence += 1
                size = len(decision.candidates)
                if not 1 <= size <= MAX_CANDIDATES:
                    raise RuntimeError('candidate count exceeds shared slot capacity')
                slot['candidates'][:size] = decision.candidates
                slot['context'][:] = decision.context
                has_oracle = options['oracle'] and job.get('learner_seat', decision.seat) == decision.seat
                if has_oracle:
                    _read_oracle(env, decision.seat, slot['oracle'])
                responses.send(('DECISION', job['job_id'], sequence, decision.seat,
                                size, decision.hand_number, has_oracle))
                action = commands.recv()
                if action[0] == 'STOP':
                    return
                if action[:3] != ('ACTION', job['job_id'], sequence):
                    raise RuntimeError('stale or invalid ACTION token')
                env.step(action[3])
            responses.send(('DONE', job['job_id'], env.summary()))
    except EOFError:
        return
    except BaseException:
        try:
            responses.send(('ERROR', traceback.format_exc()))
        except (OSError, EOFError, BrokenPipeError):
            pass
    finally:
        for slot in slots:
            _close_slot(slot)
        commands.close()
        responses.close()


def sample_serial(jobs, infer, options):
    summaries = {}
    compute_analysis = options.get('compute_analysis', True)
    for job in jobs:
        env = MatchEnv(seed=job['seed'], dealer=job['dealer'],
                       three_player=options['three_player'], lookahead=options['lookahead'],
                       max_hands=options['max_hands'], compute_analysis=compute_analysis,
                       defer_lookahead=options.get('defer_lookahead', False))
        while (decision := env.next_decision()) is not None:
            oracle = (_read_oracle(env, decision.seat) if options['oracle'] and
                      job.get('learner_seat', decision.seat) == decision.seat else None)
            request = SamplingRequest(job['job_id'], decision.seat, decision.observation,
                                      decision.candidates, decision.context, decision.hand_number,
                                      oracle, decision.analysis)
            actions = infer([request])
            if len(actions) != 1:
                raise RuntimeError('inference callback returned wrong action count')
            env.step(actions[0])
        summaries[job['job_id']] = env.summary()
    return summaries


class MultiprocessSampler:
    def __init__(self, workers=4, timeout=30.0, envs_per_worker=1):
        if (not isinstance(workers, int) or workers < 1 or
                not isinstance(envs_per_worker, int) or envs_per_worker < 1 or
                not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('workers, envs_per_worker and timeout must be positive')
        self.timeout = timeout
        self.envs_per_worker = envs_per_worker
        self.closed = False
        self.processes = []
        self.worker_slots = []
        self.slots = []
        self.send = []
        self.receive = []
        self.last_stats = {}
        self._temporary = tempfile.TemporaryDirectory(prefix='mahjong_sampler_')
        self.directory = Path(self._temporary.name)
        context = mp.get_context('spawn')
        try:
            for index in range(workers):
                w_slots = [_open_slot(self.directory, f'{index}_{local}', create=True)
                           for local in range(envs_per_worker)]
                self.worker_slots.append(w_slots)
                self.slots.append(w_slots[0])
                child_read, parent_write = context.Pipe(duplex=False)
                parent_read, child_write = context.Pipe(duplex=False)
                process = context.Process(target=_worker_main,
                                          args=(str(self.directory), index, envs_per_worker, child_read, child_write),
                                          daemon=True, name=f'mahjong-sampler-{index}')
                self.send.append(parent_write)
                self.receive.append(parent_read)
                process.start()
                self.processes.append(process)
                child_read.close()
                child_write.close()
        except BaseException:
            self.close()
            raise

    def _message(self, worker):
        end = time.monotonic() + self.timeout
        pipe = self.receive[worker]
        while True:
            if pipe.poll(min(0.05, max(0, end - time.monotonic()))):
                try:
                    message = pipe.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f'sampler worker {worker} disconnected') from exc
                if message[0] == 'ERROR':
                    raise RuntimeError(f'sampler worker {worker} failed:\n{message[1]}')
                return message
            if not self.processes[worker].is_alive():
                raise RuntimeError(f'sampler worker {worker} exited: {self.processes[worker].exitcode}')
            if time.monotonic() >= end:
                raise TimeoutError(f'sampler worker {worker} timed out')

    def sample(self, jobs, infer, options):
        if self.closed:
            raise RuntimeError('sampler is closed')
        jobs = list(jobs)
        if len({job['job_id'] for job in jobs}) != len(jobs):
            raise ValueError('job IDs must be unique')
        num_workers = len(self.processes)
        pending = deque(jobs)
        free_locals = [deque(range(self.envs_per_worker)) for _ in range(num_workers)]
        active_jobs = [{} for _ in range(num_workers)]  # local -> job_id
        pending_actions = [[] for _ in range(num_workers)]
        results = {}
        compute_analysis = options.get('compute_analysis', True)
        infer_calls = 0
        total_decisions = 0
        max_batch_size = 0
        try:
            while pending or any(active_jobs):
                in_flight = []
                for w in range(num_workers):
                    new_jobs = []
                    while pending and free_locals[w]:
                        local = free_locals[w].popleft()
                        job = pending.popleft()
                        active_jobs[w][local] = job['job_id']
                        new_jobs.append((local, job, options))
                    actions = pending_actions[w]
                    if new_jobs or actions:
                        pending_actions[w] = []
                        self.send[w].send(('STEP_BATCH', new_jobs, actions))
                        in_flight.append(w)

                requests, tokens = [], []
                for w in in_flight:
                    message = self._message(w)
                    if message[0] != 'BATCH':
                        raise RuntimeError('unexpected worker response')
                    _, decisions, dones = message
                    for local, job_id, summary in dones:
                        if active_jobs[w].get(local) != job_id:
                            raise RuntimeError('worker returned a stale job ID')
                        del active_jobs[w][local]
                        free_locals[w].append(local)
                        results[job_id] = summary
                    for local, job_id, seq, seat, size, hand, has_oracle in decisions:
                        if active_jobs[w].get(local) != job_id:
                            raise RuntimeError('worker returned a stale job ID')
                        if not 1 <= size <= MAX_CANDIDATES:
                            raise RuntimeError('invalid shared candidate count')
                        slot = self.worker_slots[w][local]
                        analysis = slot['analysis'] if compute_analysis else None
                        requests.append(SamplingRequest(
                            job_id, seat, slot['observation'].T,
                            slot['candidates'][:size], slot['context'], hand,
                            slot['oracle'] if has_oracle else None, analysis,
                        ))
                        tokens.append((w, local, job_id, seq))

                if requests:
                    chosen = infer(requests)
                    if len(chosen) != len(tokens):
                        raise RuntimeError('inference callback returned wrong action count')
                    infer_calls += 1
                    total_decisions += len(requests)
                    if len(requests) > max_batch_size:
                        max_batch_size = len(requests)
                    for request, (w, local, job_id, seq), action in zip(requests, tokens, chosen):
                        if not isinstance(action, Integral) or not 0 <= action < len(request.candidates):
                            raise ValueError('inference returned an illegal candidate index')
                        pending_actions[w].append((local, job_id, seq, int(action)))

            self.last_stats = {
                'infer_calls': infer_calls,
                'total_decisions': total_decisions,
                'mean_batch_size': (total_decisions / infer_calls) if infer_calls else 0.0,
                'max_batch_size': max_batch_size,
                'capacity': num_workers * self.envs_per_worker,
            }
            return results
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        for pipe in self.send:
            try:
                pipe.send(('STOP',))
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        for pipe in self.send + self.receive:
            pipe.close()
        for w_slots in self.worker_slots:
            for slot in w_slots:
                _close_slot(slot)
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
