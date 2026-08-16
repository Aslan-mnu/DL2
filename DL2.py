import torch
import torch.nn as nn
import torch.optim as optim

# 1. Dataset 
X = torch.tensor([
    [2000, 480, 7000],
    [2500, 520, 6000],
    [3000, 560, 5000],
    [3500, 610, 4000],
    [4200, 650, 3500],
    [5000, 700, 2500],
    [6000, 750, 1500],
    [7500, 810, 500],
], dtype=torch.float32)

y = torch.tensor([
    [0],
    [0],
    [0],
    [1],
    [1],
    [1],
    [1],
    [1],
], dtype=torch.float32).view(-1, 1)   

# 2. Normalize
X_norm = X.clone()                
X_norm[:, 0] = X[:, 0] / 10000.0  
X_norm[:, 1] = X[:, 1] / 850.0    
X_norm[:, 2] = X[:, 2] / 10000.0  

# 3. Model 
class CreditNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 3 input -> 8 neuron
        self.fc1 = nn.Linear(3, 8)
        # 8 neuron -> 1 cixis
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))      
        x = torch.sigmoid(self.fc2(x))  
        return x

model = CreditNet()
criterion = nn.BCELoss()                 
optimizer = optim.Adam(model.parameters(), lr=0.01)

# # 4. Training loop
# epochs = 2000
# for epoch in range(epochs):
#     y_pred = model(X_norm)      
#     loss = criterion(y_pred, y) 

#     optimizer.zero_grad()       
#     loss.backward()             
#     optimizer.step()            

#     if (epoch + 1) % 400 == 0:
#         print(f"Epoch {epoch+1}/{epochs}, Loss = {loss.item():.4f}")

# # 5. Training accuracy
# with torch.no_grad():
#     probs = model(X_norm)              
#     preds = (probs >= 0.5).float()       
#     accuracy = (preds == y).float().mean().item() * 100
#     print(f"\nTrain Accuracy = {accuracy:.2f}%")

# # 6. Proqnoz
# new_customers = torch.tensor([
#     [2800, 540, 5500],   # A
#     [4000, 640, 3000],   # B
#     [7000, 790, 1000],   # C
# ], dtype=torch.float32)

# new_norm = new_customers.clone()
# new_norm[:, 0] = new_customers[:, 0] / 10000.0
# new_norm[:, 1] = new_customers[:, 1] / 850.0
# new_norm[:, 2] = new_customers[:, 2] / 10000.0

# names = ["A", "B", "C"]

# with torch.no_grad():
#     new_probs = model(new_norm)
#     new_preds = (new_probs >= 0.5).float()

#     for i in range(len(new_customers)):
#         result = "TESDIQLENDI" if new_preds[i].item() == 1 else "TESDIQLENMEDI"
#         print(
#             f"Customer={names[i]} | Approval_Prob={new_probs[i].item():.2f} | "
#             f"Result={result}"
#         )