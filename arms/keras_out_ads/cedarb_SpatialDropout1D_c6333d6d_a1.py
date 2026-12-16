import pickle
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))

if 'rate' not in data or not isinstance(data['rate'], (int, float)) or not (0 <= data['rate'] < 1):
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)