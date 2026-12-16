import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/e58d61fa55f27984a193268b4bf3dd316397ee6e.p', 'rb'))

if 'cell' in data and isinstance(data['cell'], np.ndarray):
    data['cell'] = tensorflow.nn.RNNCellBasicLSTMCell(num_units=1)

data = {k: v for k, v in data.items() if k not in ('residual_fn', 'residual_with_pow_two')}

tensorflow.nn.RNNCellResidualWrapper(**data)