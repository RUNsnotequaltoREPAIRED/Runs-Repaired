import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/9cc21be1c7f26daaee4648f9fb9c4cfdc945664d.p', 'rb'))

if isinstance(data, dict) and data.get('name') is not None:
    sanitized = re.sub(r'[^A-Za-z0-9_.\-]', '_', str(data['name']))
    data['name'] = sanitized if sanitized else 'layer'

tensorflow.keras.layers.Layer(**data)