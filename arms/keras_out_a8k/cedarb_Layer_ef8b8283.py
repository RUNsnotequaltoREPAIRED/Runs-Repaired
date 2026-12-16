import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/ef8b8283223e514500993b4d2331aea0a944c53a.p', 'rb'))

if not isinstance(data, dict):
    data = {}

kwargs = {}

trainable = data.get('trainable', True)
if isinstance(trainable, bool):
    kwargs['trainable'] = trainable

name = data.get('name')
if isinstance(name, str) and name.isidentifier():
    kwargs['name'] = name

dynamic = data.get('dynamic', False)
if isinstance(dynamic, bool):
    kwargs['dynamic'] = dynamic

dtype = data.get('dtype')
if dtype is not None:
    if isinstance(dtype, tensorflow.dtypes.DType):
        kwargs['dtype'] = dtype
    else:
        try:
            tensorflow.dtypes.as_dtype(dtype)
            kwargs['dtype'] = dtype
        except (TypeError, ValueError):
            try:
                tensorflow.keras.mixed_precision.experimental.Policy(dtype)
                kwargs['dtype'] = dtype
            except Exception:
                pass

tensorflow.keras.layers.Layer(**kwargs)