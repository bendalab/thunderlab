import pytest
import os
import sys
import numpy as np

from pathlib import Path
from datetime import datetime, timedelta

import thunderlab.datawriter as dw
import thunderlab.dataloader as dl


relacs_path = 'test_relacs'
fishgrid_path = 'test_fishgrid'


def generate_data(duration=100.0):
    rate = 44100.0
    channels = 4
    amax = 20.0
    t = np.arange(int(duration*rate))/rate
    data = 18*np.sin(2.0*np.pi*880.0*t) * t/duration
    data = data.reshape((-1, 1))
    for k in range(data.shape[1], channels):
        data = np.hstack((data, data[:,0].reshape((-1, 1))/k))
    info = dict(Comment='good',
                Recording=dict(Experimenter='John Doe',
                               Temperature='23.8°C'),
                Subject=dict(Species='Apteronotus leptorhynchus',
                             Sex='Female', Size='12cm'),
                Weather='bad')
    return data, rate, amax, info


def generate_markers(maxi):
    locs = np.random.randint(10, maxi-10, (5, 2))
    locs = locs[np.argsort(locs[:,0]),:]
    locs[:,1] = np.random.randint(0, 20, len(locs))
    labels = np.zeros((len(locs), 2), dtype=np.object_)
    for i in range(len(labels)):
        labels[i,0] = chr(ord('a') + i % 26)
        labels[i,1] = chr(ord('A') + i % 26)*5
    return locs, labels


def remove_files(path):
    path = Path(path)
    if path.is_dir():
        for root, dirs, files in path.walk(top_down=False):
            for name in files:
                (root / name).unlink()
        path.rmdir()

        
@pytest.fixture   
def remove_relacs_files():
    yield
    remove_files(relacs_path)

    
@pytest.fixture   
def remove_fishgrid_files():
    yield
    remove_files(fishgrid_path)

    
def check_random_reading(data, full_data):
    assert data.channels == full_data.shape[1], 'channels differ'
    assert data.frames == full_data.shape[0], 'frames differ'
    assert np.all(data.shape == full_data.shape), 'shape differs'
    assert data.ndim == full_data.ndim, 'ndim differs'
    
    tolerance = data.ampl_max*2.0**(-15)
    nframes = int(1.5*data.rate)
    # check access:
    ntests = 1000
    step = int(len(data)/ntests)
    success = -1
    print('    check random single frame access...')
    for inx in np.random.randint(0, len(full_data), ntests):
        if np.any(np.abs(full_data[inx] - data[inx]) > tolerance):
            print(inx, full_data[inx] - data[inx])
            success = inx
            break
    assert success < 0, 'single random frame access failed at index %d' % (success)
    print('    check random frame slice access...')
    for inx in np.random.randint(0, len(full_data)-nframes, ntests):
        if np.any(np.abs(full_data[inx:inx+nframes] - data[inx:inx+nframes]) > tolerance):
            success = inx
            break
    assert success < 0, 'random frame slice access failed at index %d' % (success)
    print('    check forward slice access...')
    for inx in range(0, len(full_data)-nframes, step):
        if np.any(np.abs(full_data[inx:inx+nframes] - data[inx:inx+nframes]) > tolerance):
            success = inx
            break
    assert success < 0, 'frame slice access forward failed at index %d' % (success)
    print('    check backward slice access...')
    for inx in range(len(full_data)-nframes, 0, -step):
        if np.any(np.abs(full_data[inx:inx+nframes] - data[inx:inx+nframes]) > tolerance):
            success = inx
            break
    assert success < 0, 'frame slice access backward failed at index %d' % (success)


def check_reading(filename, data, **kwargs):
    # load full data:
    full_data, rate, unit, amax = dl.load_data(filename, **kwargs)
    tolerance = amax*2.0**(-15)
    assert np.all(data.shape == full_data.shape), 'full load failed: shape'
    assert np.all(np.abs(data - full_data) < tolerance), 'full load failed: data'
    check_random_reading(dl.DataLoader(filename, **kwargs), data)

    
def test_container():
    print()
    data, rate, amax, info = generate_data()
    locs, labels = generate_markers(len(data))
    # pickle:
    print('pickle:')
    for encoding in reversed(dw.encodings_pickle()):
        print(f'  encoding {encoding}:')
        filename = dw.write_pickle('test', data, rate, amax, 'mV', info,
                                   locs, labels, encoding=encoding)
        check_reading(filename, data)
        md = dl.metadata(filename)
        assert info == md, 'pickle metadata'
        filename.unlink()
    for rm in ['rate', 'interval', 'time']:
        print(f'  ratemode {rm}')
        filename = dw.write_pickle('test', data, rate, amax, 'mV', info,
                                   locs, labels, ratemode=rm)
        full_data, frate, funit, famax = dl.load_data(filename)
        assert np.all(full_data.shape == data.shape), 'pickle ratemode shape'
        assert frate == rate, 'pickle ratemode rate'
        filename.unlink()
    filename = dw.write_data('test', data, rate, amax, 'mV', info,
                             locs, labels, format='pkl')
    full_data, rate, unit, rmax = dl.load_data(filename)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full pickle load failed'
    llocs, llabels = dl.markers(filename)
    assert np.all(locs == llocs), 'pickle same locs'
    assert np.all(labels == llabels), 'pickle same labels'
    with dl.DataLoader(filename) as sf:
        llocs, llabels = sf.markers()
        assert np.all(locs == llocs), 'pickle same locs'
        assert np.all(labels == llabels), 'pickle same labels'
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'invalid file_paths[0]'
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename).resolve(), 'returned wrong file name'
            assert i == inx, 'returned wrong index'
    filename.unlink()

    # numpy:
    print('numpy:')
    for encoding in dw.encodings_numpy():
        print(f'  encoding {encoding}:')
        filename = dw.write_numpy('test', data, rate, amax, 'mV',
                                  info, locs, labels, encoding=encoding)
        check_reading(filename, data)
        md = dl.metadata(filename)
        assert info == md, 'numpy metadata'
        filename.unlink()
    for rm in ['rate', 'interval', 'time']:
        print(f'  ratemode {rm}')
        filename = dw.write_numpy('test', data, rate, amax, 'mV', info,
                                   locs, labels, ratemode=rm)
        full_data, frate, funit, famax = dl.load_data(filename)
        assert np.all(full_data.shape == data.shape), 'numpy ratemode shape'
        assert frate == rate, 'numpy ratemode rate'
        filename.unlink()
    filename = dw.write_data('test', data, rate, amax, 'mV',
                             info, locs, labels, format='npz')
    full_data, rate, unit, rmax = dl.load_data(filename)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full numpy load failed'
    llocs, llabels = dl.markers(filename)
    assert np.all(locs == llocs), 'numpy same locs'
    assert np.all(labels == llabels), 'numpy same labels'
    with dl.DataLoader(filename) as sf:
        llocs, llabels = sf.markers()
        assert np.all(locs == llocs), 'numpy same locs'
        assert np.all(labels == llabels), 'numpy same labels'
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'invalid file_paths[0]'
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename).resolve(), 'returned wrong file name'
            assert i == inx, 'returned wrong index'
    filename.unlink()

    # mat:
    print('mat:')
    for encoding in dw.encodings_mat():
        print(f'  encoding {encoding}:')
        filename = dw.write_mat('test', data, rate, amax, 'mV', info,
                                locs, labels, encoding=encoding)
        check_reading(filename, data)
        md = dl.metadata(filename)
        assert info == md, 'mat metadata'
        filename.unlink()
    for rm in ['rate', 'interval', 'time']:
        print(f'  ratemode {rm}')
        filename = dw.write_mat('test', data, rate, amax, 'mV', info,
                                locs, labels, ratemode=rm)
        full_data, frate, funit, famax = dl.load_data(filename)
        assert np.all(full_data.shape == data.shape), 'mat ratemode shape'
        assert frate == rate, 'mat ratemode rate'
        filename.unlink()
    filename = dw.write_data('test', data, rate, amax, 'mV',
                             info, locs, labels, format='mat')
    full_data, rate, unit, rmax = dl.load_data(filename)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full mat load failed'
    llocs, llabels = dl.markers(filename)
    assert np.all(locs == llocs), 'mat same locs'
    assert np.all(labels == llabels), 'mat same labels'
    with dl.DataLoader(filename) as sf:
        llocs, llabels = sf.markers()
        assert np.all(locs == llocs), 'mat same locs'
        assert np.all(labels == llabels), 'mat same labels'
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'invalid file_paths[0]'
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename).resolve(), 'returned wrong file name'
            assert i == inx, 'returned wrong index'
    filename.unlink()
    
    
def test_hdf5():
    print()
    data, rate, amax, info = generate_data()
    locs, labels = generate_markers(len(data))
    print('hdf5:')
    for encoding in reversed(dw.encodings_hdf5()):
        print(f'  encoding {encoding}:')
        filename = dw.write_hdf5('test', data, rate, amax, 'mV', info,
                                 locs, labels, encoding=encoding)
        check_reading(filename, data)
        md = dl.metadata(filename)
        assert info == md, 'hdf5 metadata'
        filename.unlink()
    for rm in ['rate', 'interval', 'time']:
        print(f'  ratemode {rm}')
        filename = dw.write_hdf5('test', data, rate, amax, 'mV', info,
                                 locs, labels, ratemode=rm)
        full_data, frate, funit, famax = dl.load_data(filename)
        assert np.all(full_data.shape == data.shape), 'hdf5 ratemode shape'
        assert frate == rate, 'hdf5 ratemode rate'
        filename.unlink()
    filename = dw.write_data('test', data, rate, amax, 'mV', info,
                             locs, labels, format='hdf5')
    full_data, rate, unit, rmax = dl.load_data(filename)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full hdf5 load failed'
    llocs, llabels = dl.markers(filename)
    assert np.all(locs == llocs), 'hdf5 same locs'
    assert np.all(labels == llabels), 'hdf5 same labels'
    with dl.DataLoader(filename) as sf:
        llocs, llabels = sf.markers()
        assert np.all(locs == llocs), 'hdf5 same locs'
        assert np.all(labels == llabels), 'hdf5 same labels'
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'invalid file_paths[0]'
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename).resolve(), 'returned wrong file name'
            assert i == inx, 'returned wrong index'
    filename.unlink()

    
def test_relacs(remove_relacs_files):
    data, rate, amax, info = generate_data()
    dw.write_metadata_text(sys.stdout, info)
    dw.write_relacs(relacs_path, data, rate, amax, 'mV', metadata=info)
    dl.metadata_relacs(relacs_path + '/info.dat')
    check_reading(relacs_path, data)
    with dl.DataLoader(relacs_path) as sf:
        assert sf.basename() == relacs_path, 'relacs wrong basename'
        assert sf.basename(sf.filepath) == relacs_path, 'relacs wrong basename'
        assert sf.basename(sf.file_paths[0]) == relacs_path, 'relacs wrong basename'
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(relacs_path).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(relacs_path).resolve(), 'invalid file_paths[0]'
    remove_files(relacs_path)
    dw.write_relacs(relacs_path, data[:,0], rate, amax, 'mV',
                    metadata=info)
    check_reading(relacs_path, data[:,:1])


def test_fishgrid(remove_fishgrid_files):
    data, rate, amax, info = generate_data()
    locs, labels = generate_markers(len(data))
    dw.write_fishgrid(fishgrid_path, data, rate, amax, 'mV',
                      metadata=info, locs=locs, labels=labels)
    check_reading(fishgrid_path, data)
    llocs, llabels = dl.markers(fishgrid_path)
    assert np.all(locs == llocs), 'fishgrid same locs'
    assert np.all(labels == llabels), 'fishgrid same labels'
    with dl.DataLoader(fishgrid_path) as sf:
        assert sf.basename() == fishgrid_path, 'fishgrid wrong basename'
        assert sf.basename(sf.filepath) == fishgrid_path, 'fishgrid wrong basename'
        assert sf.basename(sf.file_paths[0]) == fishgrid_path, 'fishgrid wrong basename'
        llocs, llabels = sf.markers()
        assert np.all(locs == llocs), 'fishgrid same locs'
        assert np.all(labels == llabels), 'fishgrid same labels'
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(fishgrid_path).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(fishgrid_path).resolve(), 'invalid file_paths[0]'
    remove_files(fishgrid_path)
    dw.write_fishgrid(fishgrid_path, data[:,0], rate, amax, 'mV',
                      metadata=info)
    check_reading(fishgrid_path, data[:,:1])

    
def test_txt():
    print()
    data, rate, amax, info = generate_data()
    locs, labels = generate_markers(len(data))
    print('txt:')
    formats = ['TXT', 'DAT', 'CSV']
    for fmt in dw.formats_txt():
        print(f'  format {fmt}:')
        filename = dw.write_txt('test', data, rate, amax, 'mV', info,
                                locs, labels, format=fmt)
        check_reading(filename, data)
        md = dl.metadata(filename)
        assert info == md, 'txt metadata'
        filename.unlink()
    filename = dw.write_data('test', data, rate, amax, 'mV', info,
                             locs, labels, format='txt')
    full_data, rate, unit, rmax = dl.load_data(filename)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full txt load failed'
    with dl.DataLoader(filename) as sf:
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'invalid file_paths[0]'
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename).resolve(), 'returned wrong file name'
            assert i == inx, 'returned wrong index'
    for fn in filename.parent.glob(filename.stem + '*.*'):
        fn.unlink()

    
def test_raw():
    print()
    data, rate, amax, info = generate_data()
    locs, labels = generate_markers(len(data))
    print('raw:')
    encodings = {'PCM_16': 'i2',
                 'PCM_32': 'i4',
                 'PCM_64': 'i8',
                 'FLOAT': 'f',
                 'DOUBLE': 'd'}
    for encoding in dw.encodings_raw():
        print(f'  encoding {encoding}:')
        filename = dw.write_raw('test', data, rate, amax, 'mV', info,
                                locs, labels, encoding=encoding)
        check_reading(filename, data, rate=rate, channels=data.shape[1],
                      encoding=encoding, amax=amax)
        md = dl.metadata(filename)
        from audioio import print_metadata
        print_metadata(info)
        print_metadata(md)
        assert info == md, 'raw metadata'
        filename.unlink()
    filename = dw.write_data('test', data, rate, amax, 'mV', info,
                             locs, labels, format='raw', encoding='PCM_16')
    full_data, rate, unit, rmax = dl.load_data(filename, rate=rate,
                                               channels=data.shape[1],
                                               encoding='PCM_16', amax=amax)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full raw load failed'
    with dl.DataLoader(filename, rate=rate, channels=data.shape[1],
                       encoding='PCM_16', amax=amax) as sf:
        assert isinstance(sf.filepath, Path), 'filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'invalid filepath'
        assert len(sf.file_paths) == 1, 'invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'invalid file_paths[0]'
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename).resolve(), 'returned wrong file name'
            assert i == inx, 'returned wrong index'
    for fn in filename.parent.glob(filename.stem + '*.*'):
        fn.unlink()

    
def test_audioio():
    data, rate, amax, info = generate_data()
    locs, labels = generate_markers(len(data))
    filename = dw.write_audioio('test.wav', data, rate, amax, 'mV',
                                metadata=info, locs=locs, labels=labels)
    full_data, rate, unit, rmax = dl.load_data(filename)
    tolerance = rmax*2.0**(-15)
    assert np.all(np.abs(data - full_data)<tolerance), 'full audio load failed'
    with dl.DataLoader(filename) as sf:
        name = Path(filename).stem
        assert sf.basename() == name, 'audioio wrong basename'
        assert sf.basename(sf.filepath) == name, 'audioio wrong basename'
        assert sf.basename(sf.file_paths[0]) == name, 'audioio wrong basename'
        llocs, llabels = sf.markers()
        assert np.all(locs == llocs), 'audioio same locs'
        assert np.all(labels == llabels), 'audioio same labels'
        assert isinstance(sf.filepath, Path), 'audioio filepath is not Path'
        assert sf.filepath.resolve() == Path(filename).resolve(), 'audioio invalid filepath'
        assert len(sf.file_paths) == 1, 'audioio invalid len of file_paths'
        assert isinstance(sf.file_paths[0], Path), 'audioio file_paths[0] is not Path'
        assert sf.file_paths[0].resolve() == Path(filename).resolve(), 'audioio invalid file_paths[0]'
    filename.unlink()

    info['gain'] = f'{amax:g}mV'
    filename = dw.write_audioio('test.wav', data, rate, None, None,
                                metadata=info)
    full_data, rate, unit, rmax = dl.load_data(filename)
    assert unit == 'mV'
    check_reading(filename, data)
    filename.unlink()


def test_multiple():
    # data:
    nfiles = 20
    dl.DataLoader.max_open_files = 4
    dl.DataLoader.max_open_loaders = 8
    data, rate, amax, info = generate_data(nfiles*20.0)
    locs, labels = generate_markers(len(data))
    start_time = datetime.now()
    filename = 'test{:02d}.npz'
    n = len(data) // nfiles
    files = []
    for k in range(nfiles):
        i0 = k*n
        i1 = (k+1)*n
        md = dict(DateTimeOriginal=start_time.isoformat())
        mlocs = locs[(locs[:, 0] >= i0) & (locs[:, 0] < i1),:]
        mlocs[:, 0] -= i0
        mlabels = labels[(locs[:, 0] >= i0) & (locs[:, 0] < i1),:]
        fn = dw.write_numpy(filename.format(k + 1), data[i0:i1, :],
                            rate, amax, 'mV',
                            encoding='PCM_16', metadata=md,
                            locs=mlocs, labels=mlabels)
        start_time += timedelta(seconds=n/rate)
        files.append(fn)
    # check:
    sf1 = dl.DataLoader(files, 10.0, 2.0)
    llocs, llabels = sf1.markers()
    assert len(locs) == len(llocs), 'number of marker locs differ'
    assert len(labels) == len(llabels), 'number of marker labels differ'
    assert np.all(locs == llocs), 'multiple same locs'
    assert np.all(labels == llabels), 'multiple same labels'
    sf2 = dl.DataLoader(sf1.file_paths, 10.0, 2.0, verbose=0,
                        rate=sf1.rate, channels=sf1.channels,
                        unit=sf1.unit, amax=sf1.ampl_max,
                        end_indices=sf1.end_indices)
    assert sf2.filepath.resolve() == Path(files[0]).resolve(), 'invalid filepath'
    assert len(sf2.file_paths) == nfiles, 'invalid len of file_paths'
    for k in range(nfiles):
        assert isinstance(sf2.file_paths[k], Path), f'file_paths[k] is not Path'
        assert sf2.file_paths[k].resolve() == Path(files[k]).resolve(), f'invalid file_paths[{k}]'
    for sf in [sf1, sf2]:
        check_random_reading(sf, data)
        for inx in np.random.randint(0, len(sf), 50):
            fname, i = sf.get_file_index(inx)
            assert fname.resolve() == Path(filename.format(1 + inx//n)).resolve(), 'returned wrong file name'
            assert i == inx%n, 'returned wrong index'
        sf.close()
    for k in range(nfiles):
        Path(filename.format(k+1)).unlink()

    
def test_main(remove_fishgrid_files):
    data, rate, amax, info = generate_data()
    filename = dw.write_fishgrid(fishgrid_path, data[:10*int(rate)],
                                 rate, amax, 'mV', info)
    dl.main(os.fsdecode(filename))
    dl.main('-p', os.fsdecode(filename))
    
