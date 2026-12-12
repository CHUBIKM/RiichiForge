import numpy as np
import pytest
import mahjong_core as core


def test_in_place_guarded_slice_and_no_conversion():
    engine = core.RiichiEngine(29)
    parent = np.full(34 * 64 + 2, -77, dtype=np.float32)
    out = parent[1:-1].reshape(34, 64)
    address = out.ctypes.data
    result = engine.get_obs_matrix(out, 0, False)
    assert result is out and result.ctypes.data == address
    assert np.shares_memory(result, parent)
    assert parent[0] == parent[-1] == -77
    assert np.isfinite(out).all() and (out != -77).all()
    info = engine.observe_info(0)
    expected = np.bincount([t.type for t in info['concealed']], minlength=34)
    np.testing.assert_array_equal(out[:, :4].sum(1), expected)
    engine.get_obs_matrix(out, 1, False)
    expected = np.bincount([t.type for t in engine.observe_info(1)['concealed']], minlength=34)
    np.testing.assert_array_equal(out[:, :4].sum(1), expected)


def bad_arrays():
    yield np.empty((34, 64), dtype=np.float64)
    yield np.empty((34, 64), dtype=np.uint8)
    yield np.empty((64, 34), dtype=np.float32)
    yield np.empty((34 * 64,), dtype=np.float32)
    yield np.empty((34, 128), dtype=np.float32)[:, ::2]
    yield np.empty((34, 64), dtype=np.float32, order='F')
    yield np.empty((34, 64), dtype=np.dtype('>f4'))
    readonly = np.zeros((34, 64), dtype=np.float32)
    readonly.flags.writeable = False
    yield readonly
    yield np.ndarray((34, 64), dtype=np.float32, buffer=bytearray(34 * 64 * 4 + 1), offset=1)


@pytest.mark.parametrize('out', list(bad_arrays()))
def test_invalid_buffers_rejected(out):
    with pytest.raises((ValueError, TypeError)):
        core.RiichiEngine().get_obs_matrix(out, 0)


def test_invalid_seats_lists_and_info_boundary():
    engine = core.RiichiEngine(0, True)
    out = np.zeros((34, 64), dtype=np.float32)
    with pytest.raises(ValueError):
        engine.get_obs_matrix(out, 3)
    with pytest.raises(TypeError):
        engine.get_obs_matrix(out.tolist(), 0)
    for seat in range(3):
        info = engine.observe_info(seat)
        assert len(info['players']) == 3
        assert len(info['concealed']) == (14 if seat == 0 else 13)
        assert len(info['dora_indicators']) == 1
        for player in info['players']:
            assert set(player) == {'points', 'riichi', 'double_riichi', 'ippatsu_active', 'kita_count', 'melds', 'river'}
        assert not ({'wall', 'ura_dora', 'opponent_hands'} & set(info))


def test_shared_mapping_is_written_by_another_process(tmp_path):
    import subprocess
    import sys
    path = tmp_path / 'observations.bin'
    out = np.memmap(path, mode='w+', dtype=np.float32, shape=(34, 64))
    out.fill(-1)
    subprocess.run([sys.executable, '-c', '''
import sys
import numpy as np
import mahjong_core as core
out = np.memmap(sys.argv[1], mode='r+', dtype=np.float32, shape=(34,64))
core.RiichiEngine(13).get_obs_matrix(out, 0, False)
''', str(path)], check=True, timeout=30)
    expected = np.empty((34, 64), dtype=np.float32)
    core.RiichiEngine(13).get_obs_matrix(expected, 0, False)
    np.testing.assert_array_equal(out, expected)
    assert (out != -1).all()
