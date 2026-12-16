import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/64ea64cc4c81b547cbf37b841dc2f4f06c73732d.p', 'rb'))
data = {k: (v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v) for k, v in data.items()}
if 'cell' in data and isinstance(data['cell'], np.ndarray):
    data['cell'] = data['cell'].item()
tensorflow.nn.RNNCellDeviceWrapper(**data)