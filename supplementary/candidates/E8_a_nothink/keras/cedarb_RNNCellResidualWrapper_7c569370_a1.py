import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7c569370bde936e68eb284830d306ecff8aac2c5.p', 'rb'))

if isinstance(data, np.ndarray):
    data = {'cell': tensorflow.nn.RNNCellBasic(data)}

tensorflow.nn.RNNCellResidualWrapper(**data)