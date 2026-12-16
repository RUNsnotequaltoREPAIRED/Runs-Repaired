import pickle
import tensorflow

# rate removed: pickled value was an array; layer uses default rate=0.5
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a5ddc689419c9578ae64091e294e140853a095df.p', 'rb'))
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)