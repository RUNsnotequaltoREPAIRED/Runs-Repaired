import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a601cd82ddf6b076da22c4dccb613c213afce6c7.p', 'rb'))

rate = data.get('rate', 0.5)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = float(np.asarray(rate).reshape(-1)[0]) if len(rate) > 0 else 0.5
else:
    rate = float(rate)
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)