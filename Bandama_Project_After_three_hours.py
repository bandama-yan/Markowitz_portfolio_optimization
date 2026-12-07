import numpy as np
import cvxpy as cp
import time as time
from utils import*
import pandas as pd
from scipy.optimize import minimize


#Q1
n=20
m=30
np.random.seed(1)
A=np.random.randn(m,n)
b=np.random.randn(m)
x=cp.Variable(n)
obj=cp.Minimize(0.5*cp.sum_squares(A@x-b))
constraints=[x>=0, x<=1]
prob=cp.Problem(obj, constraints)
result=prob.solve()
print("CVXPY solution =", x.value)
print("CVXPY optimal cost =", prob.value)


# Q2
ns = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
ms = [30, 60, 90, 130, 160, 190, 210, 240, 270, 300]

times = []
for n, m in zip(ns, ms):
    A = np.random.randn(m, n)
    b = np.random.randn(m)
    x = cp.Variable(n)

    obj = cp.Minimize(0.5 * cp.sum_squares(A @ x - b))
    cons = [x >= 0, x <= 1]
    prob = cp.Problem(obj, cons)
    start = time.time()
    prob.solve()
    end = time.time()
    times.append(end - start)
    print(f"CVXPY : n={n}, m={m}, time={end-start:.4f}s")

plt.plot(ns, times)
plt.xlabel("n")
plt.ylabel("Time (s)")
plt.title("CVXPY time function of n,m")
plt.grid()
plt.savefig("cvxpy_times.pdf")
plt.show()

# Q3
def cost(x, A, b):
    return 0.5 * np.linalg.norm(A @ x - b)**2

times_scipy = []

for n, m in zip(ns, ms):
    A = np.random.randn(m, n)
    b = np.random.randn(m)

    x0 = np.zeros(n)

    start = time.time()
    res = minimize(cost, x0, args=(A, b), method='SLSQP')
    end = time.time()

    times_scipy.append(end - start)
    print(f"SLSQP : n={n}, m={m}, time={end-start:.4f}s")

print(f"SLSQP solution = {res.x}")
print (f"SLSQP optimal cost = {cost(res.x,A,b)}")
plt.plot(ns, times_scipy)
plt.xlabel("n")
plt.ylabel("Time(s)")
plt.title("SLSQP time function of n,m")
plt.grid()
plt.savefig("slsqp_times.pdf")
plt.show()

#This SLSQP solution is worse than the CVXPY one. That can be explained by the fact the first solver is specific to convex problem and our problem is convex.


# # Q4 : See function definition in utils.py
Ytrain, Ytest = download_finance_data(n_assets=3)
mu, sigma = compute_moments(Ytrain) 
mu = np.array(mu).flatten()     
sigma = np.array(sigma)
sigma= 0.5 * (sigma + sigma.T)
x=markovitz_portfolio(mu,sigma)

# Q5 : See in  utils.py 
s_tr, s_te = compute_metrics(x, Ytrain, Ytest)

# Observe the results
print("Train expected return :", s_tr.loc['Return', 0])
print("Train variance :", s_tr.loc['Variance', 0])

print("\n2020 TEST result")
print("Test expeted return :", s_te.loc['Return', 0])
print("Test variance :", s_te.loc['Variance', 0])


max_assets = 20
train_returns, train_vars = [], []
test_returns, test_vars = [], []
for i in range(2, max_assets + 1):
    Ytrain_n, Ytest_n = download_finance_data(n_assets=i)
    mu_n, sigma_n = compute_moments(Ytrain_n)
    
    mu_n = np.array(mu_n).flatten()
    sigma_n = np.array(sigma_n)
    sigma_n = 0.5 * (sigma_n + sigma_n.T)
    
    x_markovitz_n = markovitz_portfolio(mu_n, sigma_n)
    s_tr_n, s_te_n = compute_metrics(x_markovitz_n, Ytrain_n, Ytest_n)
    
    train_returns.append(s_tr_n.loc['Return', 0])
    train_vars.append(s_tr_n.loc['Variance', 0])
    test_returns.append(s_te_n.loc['Return', 0])
    test_vars.append(s_te_n.loc['Variance', 0])

# Plot
max_assets=20
plt.figure(figsize=(10,6))
plt.plot(range(2, max_assets+1), train_returns, label="Train Expected return", marker='o')
plt.plot(range(2, max_assets+1), train_vars, label="Train Variance", marker='o')
plt.plot(range(2, max_assets+1), test_returns, label="Test Expected return", marker='x')
plt.plot(range(2, max_assets+1), test_vars, label="Test Variance", marker='x')
plt.xlabel("Assets number")
plt.ylabel("%")
plt.title("Expected return and variance evolution function of assets number")
plt.legend()
plt.grid(True)
plt.show()