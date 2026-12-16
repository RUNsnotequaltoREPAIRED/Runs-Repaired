import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/64fafcc11842d1c7571f1f8824c0c41546ce98f4.p', 'rb'))

# The pickle may store `rate` as an array; reduce it to a single valid scalar
# so that Dropout's internal check `0 <= rate <= 1` works on a scalar.
rate = data.get('rate')
if rate is not None and not np.isscalar(rate):
    arr = np.ravel(np.asarray(rate, dtype=np.float64))
    valid = arr[(arr >= 0.0) & (arr <= 1.0)]
    data['rate'] = float(valid[0]) if valid.size else 0.5
elif rate is not None:
    data['rate'] = float(rate)

tensorflow.keras.layers.Dropout(**data)