import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/a48d8f87c570ddd6ff121775ebf4ffdc9b42964c.p', 'rb'))
rate = data.get('rate')
if isinstance(rate, np.ndarray):
    data['rate'] = np.ravel(rate)[0].item()
elif isinstance(rate, (list, tuple)):
    data['rate'] = rate[0]
tensorflow.keras.layers.SpatialDropout2D(**data)