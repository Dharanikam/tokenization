import torch
torch.manual_seed(0)
import torch
torch.manual_seed(0)

# ---------- 1. Data ----------
starts = [s for s in range(1, 21) if s not in (5, 10)]

X = torch.tensor([[s, s + 1, s + 2] for s in starts], dtype=torch.float32) / 30
y = torch.tensor([[s + 3] for s in starts], dtype=torch.float32) / 30

print("X shape:", X.shape)
print("y shape:", y.shape)

# ---------- 2. Weights ----------
H = 8   # hidden state size

Wx = (torch.randn(1, H) * 0.5).requires_grad_()   # input  -> hidden
Wh = (torch.randn(H, H) * 0.3).requires_grad_()   # hidden -> hidden
b  = torch.zeros(H).requires_grad_()              # bias
Wy = (torch.randn(H, 1) * 0.5).requires_grad_()   # hidden -> output
by = torch.zeros(1).requires_grad_()              # output bias

weights = [Wx, Wh, b, Wy, by]

# ---------- 3. Forward pass ----------
def forward(X):
    h = torch.zeros(X.shape[0], H)
    for t in range(3):
        x_t = X[:, t].unsqueeze(1)
        h = torch.tanh(x_t @ Wx + h @ Wh + b)
    return h @ Wy + by

# ---------- 4. Train with manual backpropagation ----------
lr = 0.1

for epoch in range(10000):
    pred = forward(X)                    # forward pass
    loss = ((pred - y) ** 2).mean()      # loss

    loss.backward()                      # backpropagation

    with torch.no_grad():
        for w in weights:
            w -= lr * w.grad             # update weights
            w.grad.zero_()               # reset gradients

    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.6f}")

# ---------- 5. Look at the gradients ----------
pred = forward(X)
loss = ((pred - y) ** 2).mean()
loss.backward()
print("\nGradient of Wy:", Wy.grad.flatten())
for w in weights:
    w.grad.zero_()

# ---------- 6. Test on new data ----------
def predict_next(numbers):
    x = torch.tensor([numbers], dtype=torch.float32) / 30
    with torch.no_grad():
        return forward(x).item() * 30

print("\n5, 6, 7    ->", round(predict_next([5, 6, 7]), 2), "(expected 8)")
print("10, 11, 12 ->", round(predict_next([10, 11, 12]), 2), "(expected 13)")
print("2, 3, 4    ->", round(predict_next([2, 3, 4]), 2), "(expected 5)")
