import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/b1c9145a848d698e3ce4919fef8ab0466266e47b.p', 'rb'))
if isinstance(data.get('rate'), np.ndarray):
    data['rate'] = float(data['rate'].flat[0])
elif hasattr(data.get('rate'), 'item'):
    data['rate'] = float(data['rate'].item())
tensorflow.keras.layers.SpatialDropout2D(**data)