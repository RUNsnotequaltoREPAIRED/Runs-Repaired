import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/92f1a8ccbf218d7b16252dbb329fa4c9f750aa2e.p', 'rb'))
if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(np.ravel(data['rate'])[0])
elif isinstance(data.get('rate'), (list, tuple)):
    data['rate'] = float(np.ravel(data['rate'])[0])
tensorflow.keras.layers.SpatialDropout2D(**data)