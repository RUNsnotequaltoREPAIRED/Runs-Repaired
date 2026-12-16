import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/d6df3ccee40cadaef9e6593c5b6268dcfc129700.p', 'rb'))
# Note: removed argument 'cell' changed runtime layout semantics: an int was passed where a RNN cell instance is required, so residual wrapping no longer applies to a cell.
del data['cell']
tensorflow.nn.RNNCellResidualWrapper(**data)