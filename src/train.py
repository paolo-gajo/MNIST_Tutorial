# # MNIST Learning with a Fully Connected Neural Network
# This is a super quick tutorial on how to train a FCNN with PyTorch
# to predict the digits of the famous MNIST dataset.
# We first load the data, which consists of 60k training samples and 10k testing samples:

import numpy as np
from datasets import load_dataset

ds = load_dataset("ylecun/mnist")

# Let's take a look at what a single sample looks like:

sample = ds['train'][0]
img = sample['image']
label = sample['label']

img_array = np.asarray(img)
print(f'Shape of the image array: {img_array.shape}')
print(f'Label: {label}')

# Maybe you already know that the dataset contains images
# for the set of digits $d \in \{0, \dots 9\}$,
# but let's actually gather them from the training and test data just to be sure:

concatenated_data = ds['train'][:]['label'] + ds['test'][:]['label']
label_set = set(concatenated_data)
print(f'Label set: {label_set}')

# Ok, so that's confirmed, we have 10 labels,
# so let's store that so we know how many classes to predict:

K = len(label_set)
print(f'Number of labels: {K}')

# Here we're gonna prepare the dataloaders
# that will feed the data to our simple neural network.
# DataLoader is a class, and when you call
# `train_loader = torch.utils.data.dataloader.DataLoader(ds['train'], collate_fn=collate_fn, batch_size=32)`
# that creates an object called `train_loader`.
# This is an iterator, meaning you can iterate over its elements
# with a for loop, but you cannot access the i-th element,
# because that would require to store the whole thing
# into memory all at once, which would be a huge waste of memory.

import torch

def collate_fn(batch):
    # batch is a list of dicts: [{'image': ..., 'label': ...}, ...]
    arrays = np.stack([item['image'] for item in batch])
    labels = np.stack([item['label'] for item in batch])
    return {
        'array': arrays,
        'label': labels
    }

train_loader = torch.utils.data.dataloader.DataLoader(ds['train'], collate_fn=collate_fn, batch_size=32)
test_loader = torch.utils.data.dataloader.DataLoader(ds['test'], collate_fn=collate_fn, batch_size=32)

# If you wanna take a look at `train_loader`, it is not enough to print it:

print(train_loader)

# and as we said you cannot index it, since train_loader[0] would throw an error
# so what you need to do is call a for loop, which you wanna break on the first iteration
# so you don't see thousands of samples (we only care about seeing one after all,
# just to peek at what is in the dataloader):

for el in train_loader:
    # print(el)
    print(el['array'].shape)
    break

# We see that each element of the dataloader is a dictionary,
# with keys `array` and `label`. the value for the key `array`
# is a numpy array containing the [batch_size, 28, 28]-dimensional values.
# This means in each sample we have e.g. batch_size=32 image grids with dimensions 28x28.
# Each grid is a square matrix with dimensions 28x28,
# so in the first sample we have 32 matrices with dimension 28x28,
# meaning this whole sample is a tensor of dimension (32, 28, 28).
# Now that our data is ready, let's prepare our classifier.
# The classifier we're gonna use is extremely simple,
# it's a fully connected neural network with a single hidden layer
# and a classifier on top of that. Let's look through the code below:

class FCNNClassifier(torch.nn.Module):
    '''
    When we put something in the brackets of a class like above, that's another class
    from which we are inheriting whatever it's got inside it (i.e. attributes and methods to be specific).
    In this case we're `subclassing` torch.nn.Module, which is the fundamental class
    from which you wanna inherit to build any neural network in PyTorch.
    '''
    def __init__(self, img_w, img_h, num_labels = 10, hidden_dim = 100):
        '''
        When we call the class with `my_classifier = FCNNClassifier(w, h, num_labels=K)`
        the `__init__()` function (in this case this function is called the method of the class, class functions are called its methods)
        is run right away and is used to define the specific characteristics of the object returned from the class,
        i.e. whatever is on the left side of the `=` in `my_classifier = FCNNClassifier(w, h, num_labels=K, hidden_dim = 100)`.

        In particular, note that `super().__init__()` is used to run the `__init__()` method of the parent class, i.e. torch.nn.Module.
        If we don't do that, then we can't use its attributes and methods, meaning we don't have any of the code that makes the neural network work.

        Here we call the class with 4 arguments:
            w --> this is the width of the image, i.e. the FIRST of its two dimensions
            h --> this is the width of the image, i.e. the SECOND of its two dimensions
            num_labels --> this is the number of classes in the dataset
            hidden_dim --> this is how many dimensions we want in the hidden layer
            
        Remember that the weight matrix dimension [hidden_dim * input_dim] will be equal to the number of parameters in the hidden layer ONLY
        if we don't have biases, otherwise you have that the parameters will be [hidden_dim * (input_dim + 1))] = weights + biases.
        '''
        super().__init__()
        input_dim = img_h * img_w
        '''
        Here we obtain the flattened dimension of the image and then define the hidden layer with it
        which needs to project a vector of `input_dim` dimensions to a vector of `hidden_dim` dimensions.

        Projecting simply means that we multiply the input by the `self.hidden.weight` matrix and the `self.hidden.bias` vector,
        then we sum the two and we obtain the output of the hidden layer.

        The output of the hidden layer is then passed through the ReLU activation to make the output non-linear
        (a piece-wise function is non-linear by definition)
        and then we pass the output of the ReLU to the classifier, which projects `h1` to a K-dimensional vector of logits, one per class to predict.
        '''
        self.hidden = torch.nn.Linear(input_dim, hidden_dim)
        self.classifier = torch.nn.Linear(hidden_dim, num_labels)

    def forward(self, img_array):
        B, _, _ = img_array.shape
        input = img_array.reshape(B, -1)
        h1 = self.hidden(input)
        h1 = torch.relu(h1)
        logits = self.classifier(h1)
        return logits

# Classifier is a class, not an object,
# so we need to call it to create an object `my_classifier`.

w = img_array.shape[0]
h = img_array.shape[1]
my_classifier = FCNNClassifier(w, h, num_labels=K)

from torch.nn import CrossEntropyLoss
from torch.optim.adamw import AdamW
from tqdm.auto import tqdm
from sklearn.metrics import accuracy_score

optim = AdamW(params=my_classifier.parameters(), lr=1e-3)
loss_fn = CrossEntropyLoss()
num_epochs = 3
loss_list = []
acc_list = []
final_acc = -np.inf
for epoch in range(num_epochs):
    train_bar = tqdm(train_loader)
    for i, batch in enumerate(train_bar):
        input = torch.tensor(batch['array']).to(dtype=torch.float)
        label = torch.tensor(batch['label'])
        my_classifier.zero_grad() # ensure the gradients on each parameter are zero'd out before proceeding
        out = my_classifier(input) # get the output from the model
        loss = loss_fn(out, label) # calculate loss
        loss.backward() # backprop the loss to each parameter, meaning we calculate how much parameter contributes to the final loss
        optim.step() # update the model's parameters with the optimizer
        loss_list.append(loss.item())
        train_bar.set_description(f"Evaluation accuracy: {str(final_acc)}")

        # run evaluation every 10 training steps
        if i % 10 == 0 and i > 0:
            golds = []
            preds = []
            for batch in test_loader:
                input = torch.tensor(batch['array']).to(dtype=torch.float)
                label = torch.tensor(batch['label'])
                with torch.inference_mode():
                    out = my_classifier(input).argmax(dim = -1) # get model output
                    gold_batch = out.tolist() # turn output into a list and extend the `preds` list
                    label_batch = label.tolist() # get the labels and extend the `golds` list
                    golds.extend(gold_batch)
                    preds.extend(label_batch)
            final_acc = accuracy_score(golds, preds)
            acc_list.append(final_acc) # calculate the test accuracy


