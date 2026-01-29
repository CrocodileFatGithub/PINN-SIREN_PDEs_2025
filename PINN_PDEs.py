##*************** PINN written on Dec 15, 2025 **************##
##******************* Chao Duan at Caltech ******************##

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

##************************************##
##************ SIREN layer ***********##
class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            self.linear.weight.uniform_(
                -np.sqrt(6 / self.linear.in_features) / self.omega_0,
                 np.sqrt(6 / self.linear.in_features) / self.omega_0
            )

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


##************************************##
##************ SIREN network ***********##
class SIREN(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=4, omega_0=30.0):
        super().__init__()

        layers = [SineLayer(1, hidden_dim, omega_0)]
        for _ in range(num_layers - 1):
            layers.append(SineLayer(hidden_dim, hidden_dim, omega_0))

        self.net = nn.Sequential(*layers)
        self.final = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.final(self.net(x))



model = SIREN().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

##**************************************##
##************ training data ***********##
N_f = 200  # collocation points
x_f = torch.linspace(0, np.pi, N_f).view(-1, 1).to(device)
x_f.requires_grad_(True)

## Boundary points
x_bc = torch.tensor([[0.0], [np.pi]], device=device)
y_bc = torch.tensor([[0.0], [0.0]], device=device)


##************************************##
##*************** Loop ***************##
epochs = 5000

for epoch in range(epochs):
    optimizer.zero_grad()

    y = model(x_f) ## Model prediction

    ## dy/dx
    dy_dx = torch.autograd.grad(
        y, x_f,
        grad_outputs=torch.ones_like(y),
        create_graph=True
    )[0]

    ## d^2y/dx^2
    d2y_dx2 = torch.autograd.grad(
        dy_dx, x_f,
        grad_outputs=torch.ones_like(dy_dx),
        create_graph=True
    )[0]

    ## exmaple y'' = sin(x)
    physics_loss = torch.mean((d2y_dx2 - torch.sin(x_f))**2)

    ## Boundary loss
    y_bc_pred = model(x_bc)
    bc_loss = torch.mean((y_bc_pred - y_bc)**2)

    ## Total loss
    loss = physics_loss + bc_loss
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6e}")


##****************************************************##
##*********** test with analytical results ***********##

x_test = torch.linspace(0, np.pi, 200).view(-1, 1).to(device)
with torch.no_grad():
    y_pred = model(x_test)

y_exact = -torch.sin(x_test) ## analytical solution: y = -sin(x) + x/pi * sin(pi)


error = torch.mean((y_pred - y_exact)**2).item()
print("Error:", error)


##**************** output plot ****************##
x_plot = x_test.cpu().numpy()
y_pinn_plot = y_pred.cpu().numpy()
y_exact_plot = y_exact.cpu().numpy()

plt.figure(figsize=(6, 4))
plt.plot(x_plot, y_pinn_plot, label="PINN (SIREN)", linewidth=2)
plt.plot(x_plot, y_exact_plot, "--", label="Analytical: -sin(x)", linewidth=2)

plt.xlabel("x")  # x-axis
plt.ylabel("y")  # y-axis

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("pinn_vs_analytical.png", dpi=300, bbox_inches="tight")

plt.show()
