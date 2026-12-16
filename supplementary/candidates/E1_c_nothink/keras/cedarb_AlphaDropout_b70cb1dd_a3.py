import pickle
import tensorflow
# seed was removed: original value was a non-integer array; dropout randomness is now unseeded (non-deterministic)
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/b70cb1ddf1fbc0909f2b8371c0fbcc55033059db.p', 'rb'))
data.pop('seed', None)
tensorflow.keras.layers.AlphaDropout(**data)