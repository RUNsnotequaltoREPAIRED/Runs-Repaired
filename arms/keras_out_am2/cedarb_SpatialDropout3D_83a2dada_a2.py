import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/83a2dadae4912c4421b1cc61146d8bddf14f781a.p', 'rb'))
for key in data:
    if isinstance(data[key], np.ndarray):
        data[key] = float(data[key].flatten()[0])
    elif hasattr(data[key], 'item'):
        data[key] = float(data[key].item())
tensorflow.keras.layers.SpatialDropout3D(**data)