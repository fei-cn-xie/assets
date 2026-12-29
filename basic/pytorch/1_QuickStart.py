import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

# target: We’ll use the FashionMNIST dataset to train a neural network that predicts if an input image belongs to one of the following classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, or Ankle boot.
# https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html


# Download training data from open datasets.
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

# Download test data from open datasets.
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]),
)

batch_size = 64

# Create data loaders.
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in test_dataloader:
    # # torch.Size([64, 1, 28, 28])， 含义是 每批 64张灰度图，每张图28 x 28 像素
    print(f"Shape of X [N, C, H, W]: {X.shape}") # N是batch_size, C=Chanels (灰度图：C=1; RGB 彩色图：C=3), H = Hight, W = Weight
    
    print(f"Shape of y: {y.shape} {y.dtype}")
    break


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Define model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 把输入张量从 [N, C, H, W] 展平成 [N, C*H*W]。
        # 对 MNIST/FashionMNIST 灰度图，输入是 [N, 1, 28, 28]，展平后是 [N, 784]。
        # 因为后面的全连接层 nn.Linear 只接受二维输入 [batch, features]。
        self.flatten = nn.Flatten()

        #  nn.Sequential 把多个层按顺序串起来，前向传播时自动依次执行。
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512), # 输入维度 28*28 = 784，输出维度 512。
            nn.ReLU(), # max(0, x)，引入非线性
            nn.Linear(512, 512), # hidden层
            nn.ReLU(), # hidden的非线性层
            nn.Linear(512, 10) # 最后10，代表10分类
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)


# 交叉熵： y = Sum_{n=1}_{N}(-q_i * log(p_i)) # q_i是实际概率，p_i是模型输出的概率，分类任务采用one-shot模式，q_i必为1
# 交叉熵损失： L = 1/N * Sum_{n=1}_{N}(-log(p_c))
loss_fn = nn.CrossEntropyLoss()

# 优化器负责根据梯度更新模型参数。这里用的是 SGD（随机梯度下降 Stochastic Gradient Descent）
# model.parameters()：把模型所有可训练参数（权重 W 和偏置 b）交给优化器管理
# lr=1e-3：学习率 0.001，控制每步更新权重的幅度。 
# 学习率lr ==> w_i = w_i - lr * ∂L/∂w_i
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)


def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")


epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)
print("Done!")


torch.save(model.state_dict(), "model.pth")
print("Saved PyTorch Model State to model.pth")


model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("model.pth", weights_only=True))

# 
classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

model.eval()
x, y = test_data[0][0], test_data[0][1]
with torch.no_grad():
    x = x.to(device)
    pred = model(x)
    predicted, actual = classes[pred[0].argmax(0)], classes[y]
    print(f'Predicted: "{predicted}", Actual: "{actual}"')