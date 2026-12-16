import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ff0192533cc6dd005bde4ff8453a2a7f58387384.p', 'rb'))
data = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
if 'rate' in data:
    data['rate'] = float(data['rate'])
tensorflow.keras.layers.AlphaDropout(**data)