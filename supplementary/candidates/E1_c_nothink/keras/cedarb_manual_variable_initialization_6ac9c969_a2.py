import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6ac9c969d2a1c660c242da6c3fda7eb0692d55cb.p', 'rb'))
# Layout implication: removed argument may change downstream runtime variable initialization layout semantics for users of this backend flag.
data = {}
tensorflow.keras.backend.manual_variable_initialization(**data)