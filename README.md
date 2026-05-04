# Karpathy's Makemore manual backpropagation follow along code
Completed the fifth lecture of Karpath's Zero to Hero series - doing manual backpropagation for makemore.

```python
# Makemore - backpropagation champion
# the problem with backpropagation is - leaky abstraction.
# when we do loss.backward() we are depending on pytorch's/framework implementation and have no idea what this is doing
# sometimes it will magically work. and sometimes it won't and then we need to know its internal working to debug whats happening. 
# Karpathys blog - https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b
```


```python
# initial starter code same as part 3
```


```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
```


```python
# read all words 
words = open('names.txt', 'r').read().splitlines()
```


```python
# build vocabulary of chars and mappings to/from integers
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
vocab_size = len(itos)
print(stoi)
print(itos)
print(f'{vocab_size=}')
```

    {'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5, 'f': 6, 'g': 7, 'h': 8, 'i': 9, 'j': 10, 'k': 11, 'l': 12, 'm': 13, 'n': 14, 'o': 15, 'p': 16, 'q': 17, 'r': 18, 's': 19, 't': 20, 'u': 21, 'v': 22, 'w': 23, 'x': 24, 'y': 25, 'z': 26, '.': 0}
    {1: 'a', 2: 'b', 3: 'c', 4: 'd', 5: 'e', 6: 'f', 7: 'g', 8: 'h', 9: 'i', 10: 'j', 11: 'k', 12: 'l', 13: 'm', 14: 'n', 15: 'o', 16: 'p', 17: 'q', 18: 'r', 19: 's', 20: 't', 21: 'u', 22: 'v', 23: 'w', 24: 'x', 25: 'y', 26: 'z', 0: '.'}
    vocab_size=27



```python
# traing split, dev/validation split, test split
# 80%, 10%, 10%
block_size = 3 # context length: how many characters do we take to predict the next one
def build_dataset(words):
    # build the dataset
    X, Y = [], [] # x are in inputs to the NN, y are the labels for each example inside x    

    for w in words:
        #print(w)
        context = [0] * block_size
        #print(f'{context=}')
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            #print(''.join(itos[i] for i in context), '--->', itos[ix])
            context = context[1:] + [ix] # crop and append
            #print(f'{context=}')
    
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape)
    return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))

Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])
```

    torch.Size([182625, 3]) torch.Size([182625])
    torch.Size([22655, 3]) torch.Size([22655])
    torch.Size([22866, 3]) torch.Size([22866])



```python
# boiler plate code above
```


```python
# utility function we will use later when comparing manual gradients to PyTorch gradients
```


```python
def cmp(s, dt, t):
    ex = torch.all(dt == t.grad).item()
    app = torch.allclose(dt, t.grad)
    maxdiff = (dt - t.grad).abs().max().item()
    print(f'{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}')
```


```python
# MLP
n_embd = 10 # the dimensionality of the character embedding vector
n_hidden = 200 # number of neuron in the hidden layer of the mlp

g = torch.Generator().manual_seed(2147483647)  # for reproducibility
C = torch.randn((vocab_size, n_embd), generator=g)
# layer 1
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5)
b1 = torch.randn(n_hidden, generator=g) * 0.1 # using b1 for 1, its useless because of batchnorm
# Layer 2
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.1
b2 = torch.randn(vocab_size, generator=g) * 0.1
# Batchnorm representation
bngain = torch.randn((1, n_hidden)) * 0.1 + 1.0
bnbias = torch.randn((1, n_hidden)) * 0.1

# note - init many of these params in non-standard ways because 
# sometimes initing with eg all zeros could mask an incorrect implementation of backward pass

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
print(sum(p.nelement() for p in parameters))
for p in parameters: 
    p.requires_grad = True
```

    12297



```python
batch_size = 32
# construct a mini batch
ix = torch.randint(0, Xtr.shape[0], (batch_size, ), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix]
```


```python
# forward pass, "chunkated" into smaller steps that are possible to backward one at a time

emb = C[Xb] # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
# Linear layer 1
hprebn = embcat @ W1 + b1 # hidden layer pre-activation
# BatchNorm layer
bnmeani = 1/batch_size*hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani
bndiff2 = bndiff**2
bnvar = 1/(batch_size-1)*(bndiff2).sum(0, keepdim=True) # note: Bessel's correction (dividing by n-1, not n)
bnvar_inv = (bnvar + 1e-5)**-0.5
bnraw = bndiff * bnvar_inv
hpreact = bngain * bnraw + bnbias
# Non-linearity
h = torch.tanh(hpreact) # hidden layer
# Linear layer 2
logits = h @ W2 + b2 # output layer
# cross entropy loss (same as F.cross_entropy(logits, Yb))
logit_maxes = logits.max(1, keepdim=True).values
norm_logits = logits - logit_maxes # subtract max for numerical stability
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdims=True)
counts_sum_inv = counts_sum**-1 # if I use (1.0 / counts_sum) instead then I can't get backprop to be bit exact...
probs = counts * counts_sum_inv
logprobs = probs.log()
loss = -logprobs[range(batch_size), Yb].mean()

# PyTorch backward pass
for p in parameters:
  p.grad = None
for t in [logprobs, probs, counts, counts_sum, counts_sum_inv,
          norm_logits, logit_maxes, logits, h, hpreact, bnraw,
         bnvar_inv, bnvar, bndiff2, bndiff, hprebn, bnmeani,
         embcat, emb]:
  t.retain_grad()
loss.backward()
loss
```




    tensor(3.7478, grad_fn=<NegBackward0>)




```python
logprobs.shape
```




    torch.Size([32, 27])




```python
Yb
```




    tensor([ 1, 12,  0,  5,  9, 18,  9, 16,  1,  0,  0,  1,  0,  0, 14, 12,  0,  0,
             0,  8, 25,  5,  0, 20, 19, 15, 12, 22, 22,  2, 21, 18])




```python
logprobs[range(batch_size), Yb]
```




    tensor([-1.5265, -3.8961, -3.6232, -3.6544, -3.2879, -4.4685, -5.2021, -3.9873,
            -3.7050, -4.5058, -3.7422, -4.1082, -4.4263, -3.4883, -4.8040, -3.4295,
            -4.8848, -3.6098, -4.3660, -2.4915, -3.6098, -5.2341, -2.3837, -3.9580,
            -3.5715, -2.8223, -4.7857, -3.2848, -4.6978, -2.6890, -2.9144, -2.7706],
           grad_fn=<IndexBackward0>)




```python
# for
# logprobs = probs.log()
# loss = -logprobs[range(batch_size), Yb].mean()
# a good way to think is 
# loss(of 3 numbers) = -(a + b + c) / 3
# simplifying above = -a/3 - b/3 - c/3
# dloss / da = -1/3
# dloss/da = -1/n (generally)
# dloss / dlogprobs = -1/n # for everything in logprobs[range(batch_size), Yb] what about the other values of logprobs?
# doesn't matter as they don't take part in loss calculation, and hence their gradient will be 0. 
```


```python
counts.shape, counts_sum.shape
# as the shapes are different and we are multiplying, we will apply the broadcasting rule to align the sizes
```




    (torch.Size([32, 27]), torch.Size([32, 1]))




```python
# essentially shows the indices of where the max came from in the logits
plt.imshow(F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]))
```




    <matplotlib.image.AxesImage at 0x10e896670>




    
![png](output_17_1.png)
    



```python
# for the step logits = h @ W2 + b2 # output layer
dlogits.shape, h.shape, W2.shape, b2.shape
```




    (torch.Size([32, 27]),
     torch.Size([32, 200]),
     torch.Size([200, 27]),
     torch.Size([27]))




```python
# a trick to find out the dh, dW2 is to simply figure out what combination of arrays can be multiplied togerther with transpose
# to get the desired result - 
# dh = dlogits @ W2.T
# dW2 = h.T @ dlogits
# db2 = dlogits.sum(0)
```


```python
# for hpreact = bngain * bnraw + bnbias
hpreact.shape, bngain.shape, bnraw.shape, bnbias.shape
```




    (torch.Size([32, 200]),
     torch.Size([1, 200]),
     torch.Size([32, 200]),
     torch.Size([1, 200]))




```python
# Exercise 1: backprop through the whole thing manually, 
# backpropagating through exactly all of the variables 
# as they are defined in the forward pass above, one by one

dlogprobs = torch.zeros_like(logprobs)
dlogprobs[range(batch_size), Yb] = -1.0/batch_size
cmp('logprobs', dlogprobs, logprobs)

# wolfram alpha will help us get derivative of d/dx log(x) = 1/x
dprobs = (1.0 / probs) * dlogprobs # local is the first part. to make it real, we use chain rule
cmp('probs', dprobs, probs)

# this is 2 operations -
# broadcasting rule
# multiplication
# so first we backpropagate through the multiplication, then the broadcast
dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)
cmp('counts_sum_inv', dcounts_sum_inv, counts_sum_inv)

# now for back propagation throough counts as well
dcounts = counts_sum_inv * dprobs # can't do full dcounts yet as we need to do it for counts_sum as its being used twice

# for counts_sum - use WF to find the d/dx of counts_sum**-1
dcounts_sum = (-counts_sum**-2) * dcounts_sum_inv # local * chain rule
cmp('counts_sum', dcounts_sum, counts_sum)

# for counts
dcounts += torch.ones_like(counts) * dcounts_sum # adding cause we calculated initially for the first branch
cmp('counts', dcounts, counts)

# norm_logits d/dx of e**x is e**x, hence stays same
# dnorm_logits = norm_logits.exp()
# but cause counts = norm_logits.exp()
dnorm_logits = counts * dcounts
cmp('norm_logits', dnorm_logits, norm_logits)

# for dnorm_logits
# shape difference again between norm_logits, logits and logit_maxes, so broadcasting will happen
dlogits = dnorm_logits.clone()
dlogit_maxes = (-dnorm_logits).sum(1, keepdim=True)
cmp('logit_maxes', dlogit_maxes, logit_maxes)

# for second dlogits
dlogits += F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]) * dlogit_maxes
cmp('logits', dlogits, logits)

dh = dlogits @ W2.T
dW2 = h.T @ dlogits
db2 = dlogits.sum(0)
cmp('h', dh, h)
cmp('W2', dW2, W2)
cmp('b2', db2, b2)

dhpreact = (1.0 - h**2) * dh # local * chain rule
cmp('hpreact', dhpreact, hpreact)

# for hpreact = bngain * bnraw + bnbias
dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
dbnraw = bngain * dhpreact
dbnbias = dhpreact.sum(0, keepdim=True)
cmp('bngain', dbngain, bngain)
cmp('bnbias', dbnbias, bnbias)
cmp('bnraw', dbnraw, bnraw)

dbndiff = bnvar_inv * dbnraw
dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)
dbnvar = (-0.5*(bnvar + 1e-5)**-1.5) * dbnvar_inv
dbndiff2 = (1.0/(batch_size-1))*torch.ones_like(bndiff2) * dbnvar
dbndiff += (2*bndiff) * dbndiff2

cmp('bnvar_inv', dbnvar_inv, bnvar_inv)
cmp('bnvar', dbnvar, bnvar)
cmp('bndiff2', dbndiff2, bndiff2)
cmp('bndiff', dbndiff, bndiff)

dhprebn = dbndiff.clone()
dbnmeani = (-dbndiff).sum(0)
dhprebn += 1.0/batch_size * (torch.ones_like(hprebn) * dbnmeani)
cmp('bnmeani', dbnmeani, bnmeani)
cmp('hprebn', dhprebn, hprebn)

dembcat = dhprebn @ W1.T
dW1 = embcat.T @ dhprebn
db1 = dhprebn.sum(0)
cmp('embcat', dembcat, embcat)
cmp('W1', dW1, W1)
cmp('b1', db1, b1)

demb = dembcat.view(emb.shape)
cmp('emb', demb, emb)

dC = torch.zeros_like(C)
for k in range(Xb.shape[0]):
    for j in range(Xb.shape[1]):
        ix = Xb[k, j]
        dC[ix] += demb[k,j]
cmp('C', dC, C)
```

    logprobs        | exact: True  | approximate: True  | maxdiff: 0.0
    probs           | exact: True  | approximate: True  | maxdiff: 0.0
    counts_sum_inv  | exact: True  | approximate: True  | maxdiff: 0.0
    counts_sum      | exact: True  | approximate: True  | maxdiff: 0.0
    counts          | exact: True  | approximate: True  | maxdiff: 0.0
    norm_logits     | exact: True  | approximate: True  | maxdiff: 0.0
    logit_maxes     | exact: True  | approximate: True  | maxdiff: 0.0
    logits          | exact: True  | approximate: True  | maxdiff: 0.0
    h               | exact: True  | approximate: True  | maxdiff: 0.0
    W2              | exact: True  | approximate: True  | maxdiff: 0.0
    b2              | exact: True  | approximate: True  | maxdiff: 0.0
    hpreact         | exact: True  | approximate: True  | maxdiff: 0.0
    bngain          | exact: True  | approximate: True  | maxdiff: 0.0
    bnbias          | exact: True  | approximate: True  | maxdiff: 0.0
    bnraw           | exact: True  | approximate: True  | maxdiff: 0.0
    bnvar_inv       | exact: True  | approximate: True  | maxdiff: 0.0
    bnvar           | exact: True  | approximate: True  | maxdiff: 0.0
    bndiff2         | exact: True  | approximate: True  | maxdiff: 0.0
    bndiff          | exact: True  | approximate: True  | maxdiff: 0.0
    bnmeani         | exact: True  | approximate: True  | maxdiff: 0.0
    hprebn          | exact: True  | approximate: True  | maxdiff: 0.0
    embcat          | exact: True  | approximate: True  | maxdiff: 0.0
    W1              | exact: True  | approximate: True  | maxdiff: 0.0
    b1              | exact: True  | approximate: True  | maxdiff: 0.0
    emb             | exact: True  | approximate: True  | maxdiff: 0.0
    C               | exact: True  | approximate: True  | maxdiff: 0.0



```python
# Exercise 2: backprop through cross_entropy but all in one go
# to complete this challenge look at the mathematical expression of the loss,
# take the derivative, simplify the expression, and just write it out

# forward pass

# before:
# logit_maxes = logits.max(1, keepdim=True).values
# norm_logits = logits - logit_maxes # subtract max for numerical stability
# counts = norm_logits.exp()
# counts_sum = counts.sum(1, keepdims=True)
# counts_sum_inv = counts_sum**-1 # if I use (1.0 / counts_sum) instead then I can't get backprop to be bit exact...
# probs = counts * counts_sum_inv
# logprobs = probs.log()
# loss = -logprobs[range(n), Yb].mean()

# now:
loss_fast = F.cross_entropy(logits, Yb)
print(loss_fast.item(), 'diff:', (loss_fast - loss).item())
```

    3.7477853298187256 diff: -2.384185791015625e-07



```python
# backward pass

# -----------------

dlogits = F.softmax(logits, 1)
dlogits[range(batch_size), Yb] -= 1
dlogits /= batch_size
# -----------------

cmp('logits', dlogits, logits) # I can only get approximate to be true, my maxdiff is 6e-9
# we get approx as True, mainly due to the floating point wonkiness.
```

    logits          | exact: False | approximate: True  | maxdiff: 6.05359673500061e-09



```python
F.softmax(logits, 1)[0]
```




    tensor([0.0129, 0.2173, 0.0193, 0.0373, 0.0543, 0.0163, 0.0115, 0.0149, 0.0342,
            0.0218, 0.0603, 0.0068, 0.0238, 0.0063, 0.0243, 0.0179, 0.0242, 0.0064,
            0.0030, 0.0175, 0.1143, 0.0428, 0.0684, 0.0138, 0.0045, 0.0651, 0.0609],
           grad_fn=<SelectBackward0>)




```python
dlogits[0] * batch_size
```




    tensor([ 0.0129, -0.7827,  0.0193,  0.0373,  0.0543,  0.0163,  0.0115,  0.0149,
             0.0342,  0.0218,  0.0603,  0.0068,  0.0238,  0.0063,  0.0243,  0.0179,
             0.0242,  0.0064,  0.0030,  0.0175,  0.1143,  0.0428,  0.0684,  0.0138,
             0.0045,  0.0651,  0.0609], grad_fn=<MulBackward0>)




```python
plt.figure(figsize=(8,8))
plt.imshow(dlogits.detach(), cmap='gray')
```




    <matplotlib.image.AxesImage at 0x10da6de50>




    
![png](output_26_1.png)
    



```python
# Exercise 3: backprop through batchnorm but all in one go
# to complete this challenge look at the mathematical expression of the output of batchnorm,
# take the derivative w.r.t. its input, simplify the expression, and just write it out
# BatchNorm paper: https://arxiv.org/abs/1502.03167

# forward pass

# before:
# bnmeani = 1/n*hprebn.sum(0, keepdim=True)
# bndiff = hprebn - bnmeani
# bndiff2 = bndiff**2
# bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True) # note: Bessel's correction (dividing by n-1, not n)
# bnvar_inv = (bnvar + 1e-5)**-0.5
# bnraw = bndiff * bnvar_inv
# hpreact = bngain * bnraw + bnbias

# now:
hpreact_fast = bngain * (hprebn - hprebn.mean(0, keepdim=True)) / torch.sqrt(hprebn.var(0, keepdim=True, unbiased=True) + 1e-5) + bnbias
print('max diff:', (hpreact_fast - hpreact).abs().max())
```

    max diff: tensor(4.7684e-07, grad_fn=<MaxBackward1>)



```python
# backward pass

# before we had:
# dbnraw = bngain * dhpreact
# dbndiff = bnvar_inv * dbnraw
# dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)
# dbnvar = (-0.5*(bnvar + 1e-5)**-1.5) * dbnvar_inv
# dbndiff2 = (1.0/(n-1))*torch.ones_like(bndiff2) * dbnvar
# dbndiff += (2*bndiff) * dbndiff2
# dhprebn = dbndiff.clone()
# dbnmeani = (-dbndiff).sum(0)
# dhprebn += 1.0/n * (torch.ones_like(hprebn) * dbnmeani)

# calculate dhprebn given dhpreact (i.e. backprop through the batchnorm)
# (you'll also need to use some of the variables from the forward pass up above)

# -----------------
dhprebn = bngain*bnvar_inv/batch_size * (batch_size*dhpreact - dhpreact.sum(0) - batch_size/(batch_size-1)*bnraw*(dhpreact*bnraw).sum(0))
# -----------------

cmp('hprebn', dhprebn, hprebn) # I can only get approximate to be true, my maxdiff is 9e-10
```

    hprebn          | exact: False | approximate: True  | maxdiff: 9.313225746154785e-10



```python
# Exercise 4: putting it all together!
# Train the MLP neural net with your own backward pass

# init
n_embd = 10 # the dimensionality of the character embedding vectors
n_hidden = 200 # the number of neurons in the hidden layer of the MLP

g = torch.Generator().manual_seed(2147483647) # for reproducibility
C  = torch.randn((vocab_size, n_embd),            generator=g)
# Layer 1
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5)
b1 = torch.randn(n_hidden,                        generator=g) * 0.1
# Layer 2
W2 = torch.randn((n_hidden, vocab_size),          generator=g) * 0.1
b2 = torch.randn(vocab_size,                      generator=g) * 0.1
# BatchNorm parameters
bngain = torch.randn((1, n_hidden))*0.1 + 1.0
bnbias = torch.randn((1, n_hidden))*0.1

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
print(sum(p.nelement() for p in parameters)) # number of parameters in total
for p in parameters:
  p.requires_grad = True

# same optimization as last time
max_steps = 200000
batch_size = 32
n = batch_size # convenience
lossi = []

# use this context manager for efficiency once your backward pass is written (TODO)
#with torch.no_grad():

# kick off optimization
for i in range(max_steps):

  # minibatch construct
  ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
  Xb, Yb = Xtr[ix], Ytr[ix] # batch X,Y

  # forward pass
  emb = C[Xb] # embed the characters into vectors
  embcat = emb.view(emb.shape[0], -1) # concatenate the vectors
  # Linear layer
  hprebn = embcat @ W1 + b1 # hidden layer pre-activation
  # BatchNorm layer
  # -------------------------------------------------------------
  bnmean = hprebn.mean(0, keepdim=True)
  bnvar = hprebn.var(0, keepdim=True, unbiased=True)
  bnvar_inv = (bnvar + 1e-5)**-0.5
  bnraw = (hprebn - bnmean) * bnvar_inv
  hpreact = bngain * bnraw + bnbias
  # -------------------------------------------------------------
  # Non-linearity
  h = torch.tanh(hpreact) # hidden layer
  logits = h @ W2 + b2 # output layer
  loss = F.cross_entropy(logits, Yb) # loss function

  # backward pass
  for p in parameters:
    p.grad = None
  loss.backward() # use this for correctness comparisons, delete it later!

  # manual backprop! #swole_doge_meme
  # -----------------
  # YOUR CODE HERE :)
  dC, dW1, db1, dW2, db2, dbngain, dbnbias = None, None, None, None, None, None, None
  grads = [dC, dW1, db1, dW2, db2, dbngain, dbnbias]
  # -----------------

  # update
  lr = 0.1 if i < 100000 else 0.01 # step learning rate decay
  for p, grad in zip(parameters, grads):
    p.data += -lr * p.grad # old way of cheems doge (using PyTorch grad from .backward())
    #p.data += -lr * grad # new way of swole doge TODO: enable

  # track stats
  if i % 10000 == 0: # print every once in a while
    print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
  lossi.append(loss.log10().item())

  if i >= 100: # TODO: delete early breaking when you're ready to train the full net
    break
```

    12297
          0/ 200000: 3.8130



```python
# useful for checking your gradients
# for p,g in zip(parameters, grads):
#   cmp(str(tuple(p.shape)), g, p)
```


```python

```
