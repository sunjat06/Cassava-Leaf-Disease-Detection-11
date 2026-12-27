from pathlib import Path
import time, os, hashlib, zipfile, io
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from concurrent.futures import ThreadPoolExecutor
labels=['CBB','CBSD','CGM','CMD','Healthy']
def resize(im):
    return np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
def backbone(weights):
    return tf.keras.applications.EfficientNetB0(include_top=False,weights=weights,pooling='avg',input_shape=(224,224,3))
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def classifier():
    return tf.keras.Sequential([
        tf.keras.Input((1280,)),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(512,activation='relu'),
        tf.keras.layers.Dropout(0.50),
        tf.keras.layers.Dense(5,activation='softmax')])

def kernel(a,b):
    return np.exp(2.0*(a@b.T-1.0))
names=['Cassava bacterial blight','Cassava brown streak disease',
       'Cassava green mite damage','Cassava mosaic disease','Healthy']
def load_models(folder):
    base=tf.keras.models.load_model(folder/'encoder.keras',compile=False)
    head=tf.keras.models.load_model(folder/'head.keras',compile=False)
    with np.load(folder/'svm.npz',allow_pickle=False) as d:
        pars=dict(d)
    vectors=np.vstack([np.load(folder/f'part{i}.npy') for i in range(2)])
    return base,head,pars,vectors

def svm_vote(u,pars,vectors):
    # libsvm compares every pair of classes, then counts votes.
    k=kernel(u,vectors)
    edges=np.r_[0,pars['counts'].cumsum()]
    votes=np.zeros((len(u),5),int)
    pair=0
    for i in range(5):
        for j in range(i+1,5):
            a=slice(edges[i],edges[i+1])
            b=slice(edges[j],edges[j+1])
            margin=(k[:,a]@pars['coef'][j-1,a] + k[:,b]@pars['coef'][i,b] + pars['bias'][pair])
            votes[:,i]+=margin>0
            votes[:,j]+=margin<=0
            pair+=1
    return votes.argmax(1)

def predict(x,models):
    base,head,pars,vectors=models
    views=np.stack([x,x[:,::-1]]).astype('float32')
    vec=base(views,training=False).numpy().mean(axis=0,keepdims=True)
    a=svm_vote(unit(vec),pars,vectors)[0]
    b=head(vec,training=False).numpy()[0].argmax()
    return int(a),int(b)
