import numpy as np
import pytest

from mahjong.rl.sampling import MultiprocessSampler, sample_serial

OPTIONS = {'three_player': False, 'lookahead': True, 'max_hands': 256, 'oracle': False}
JOBS = [{'job_id': i, 'seed': 1000+i, 'dealer': i % 4} for i in range(2)]


def test_shared_slot_sampler_matches_serial_and_cleans_up():
    def infer(requests):
        for r in requests:
            assert np.isfinite(r.observation).all()
            assert np.isfinite(r.context).all()
            assert 1 <= len(r.candidates) <= 48
        return [0] * len(requests)
    expected = sample_serial(JOBS, infer, OPTIONS)
    with MultiprocessSampler(2) as sampler:
        directory = sampler.directory
        processes = sampler.processes[:]
        actual = sampler.sample(JOBS, infer, OPTIONS)
        assert len({p.pid for p in processes}) == 2
        assert all(p.is_alive() for p in processes)
    assert actual == expected
    assert not directory.exists()
    assert all(not p.is_alive() for p in processes)


def test_worker_error_propagates_and_pool_is_cleaned():
    sampler = MultiprocessSampler(2)
    directory = sampler.directory
    with pytest.raises(RuntimeError, match='hand limit'):
        sampler.sample(JOBS, lambda r: [0]*len(r), {**OPTIONS, 'max_hands': 1})
    assert sampler.closed and not directory.exists()
    assert all(not p.is_alive() for p in sampler.processes)


def test_inference_error_closes_workers():
    sampler = MultiprocessSampler(1)
    def fail(_):
        raise ValueError('injected inference failure')
    with pytest.raises(ValueError, match='injected'):
        sampler.sample(JOBS[:1], fail, OPTIONS)
    assert sampler.closed and not sampler.directory.exists()


def test_worker_crash_and_stale_action_are_detected():
    with MultiprocessSampler(1) as sampler:
        sampler.processes[0].terminate()
        sampler.processes[0].join()
        with pytest.raises((RuntimeError, BrokenPipeError)):
            sampler.sample(JOBS[:1], lambda r: [0], OPTIONS)
    with MultiprocessSampler(1) as sampler:
        sampler.send[0].send(('RESET', JOBS[0], OPTIONS))
        response = sampler._message(0)
        assert response[0] == 'DECISION'
        sampler.send[0].send(('ACTION', JOBS[0]['job_id'], response[2]+1, 0))
        with pytest.raises(RuntimeError, match='stale'):
            sampler._message(0)


def test_worker_timeout_and_invalid_inference_action_cleanup():
    with MultiprocessSampler(1, timeout=.01) as sampler:
        with pytest.raises(TimeoutError):
            sampler._message(0)  # No RESET sent: worker cannot produce a response.
    with MultiprocessSampler(1) as sampler:
        with pytest.raises(ValueError, match='illegal'):
            sampler.sample(JOBS[:1], lambda requests: [.5], OPTIONS)


def test_multi_env_backfill_matches_serial_and_batches_across_tables():
    many_jobs = [{'job_id': i, 'seed': 2000 + i, 'dealer': i % 4} for i in range(6)]
    expected = sample_serial(many_jobs, lambda r: [0] * len(r), {**OPTIONS, 'lookahead': False})
    with MultiprocessSampler(workers=2, envs_per_worker=2) as sampler:
        actual = sampler.sample(many_jobs, lambda r: [0] * len(r), {**OPTIONS, 'lookahead': False})
        stats = sampler.last_stats
    assert actual == expected
    assert stats['capacity'] == 4
    assert stats['max_batch_size'] == 4
    assert stats['mean_batch_size'] > 2.5
