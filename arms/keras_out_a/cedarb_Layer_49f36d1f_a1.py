import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/49f36d1fe87e3adba5984b124423517fe3574fe4.p', 'rb'))

if isinstance(data, dict) and data.get('name') is not None:
    name = data['name']
    if not isinstance(name, str):
        name = str(name)
    name = re.sub(r'[^a-zA-Z0-9_.\-]', '_', name).strip('_')
    data['name'] = name if name else 'layer'

tensorflow.keras.layers.Layer(**data)