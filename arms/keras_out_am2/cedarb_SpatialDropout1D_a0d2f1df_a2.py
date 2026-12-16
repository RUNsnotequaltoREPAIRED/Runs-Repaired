import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a0d2f1df48fa5713bed669d1468a1218e9db97aa.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = float(data[key].flat[0])
    elif hasattr(data[key], 'item'):
        data[key] = float(data[key].item())
tensorflow.keras.layers.SpatialDropout1D(**data)