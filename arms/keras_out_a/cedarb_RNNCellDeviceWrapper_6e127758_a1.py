```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6e127758b0ecf0153071429fa8efd9f4445fb9a8.p', 'rb'))

if isinstance(data, dict):
    cell = data.get('cell', None)
    if cell is None or not hasattr(cell, 'call'):
        if cell is not None:
            arr = np.asarray(cell)
            units = int(arr.shape[0]) if arr.ndim >= 1 and arr.shape[0] > 0 else 1
        else:
            units = 1
        units = max(1, min(units, 64))
        data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units)
    data.setdefault('device', '/