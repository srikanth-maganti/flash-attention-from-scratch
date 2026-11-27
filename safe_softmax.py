import numpy as np
import math
import torch
import time

x=np.arange(1,1000,1, dtype=np.float32)

def safe_softmax(x):
    n=len(x)
    maxi_old=-math.inf
    sum=0
    i=0
    t1=time.time()
    while(i<n):
        j=n-i-1
        if(i==j):
            maxi_new=max(maxi_old,x[i])
            sum=sum*math.exp(maxi_old-maxi_new)+math.exp(x[i]-maxi_new)
            maxi_old=maxi_new
            x[i]=math.exp(x[i]-maxi_old)/sum

        elif(i<j):
            maxi_new=max(maxi_old,x[i])
            maxi_new=max(maxi_new,x[j])
            sum=sum*math.exp(maxi_old-maxi_new)+math.exp(x[i]-maxi_new)+math.exp(x[j]-maxi_new)
            maxi_old=maxi_new
        else:
            x[i]=math.exp(x[i]-maxi_old)/sum
            x[j]=math.exp(x[j]-maxi_old)/sum
        
        i+=1
    t2=time.time()
    print("Time taken for manual online softmax:  ", t2-t1)
    return x

x_copy=x.copy()
result1=safe_softmax(x_copy)
print("Sum of manual softmax elements:", np.sum(result1))
# print("Manual online softmax output:  ", result1)

time2=time.time()

result2=torch.softmax(torch.tensor(x), dim=0).numpy()
# print("PyTorch softmax output:        ", result2)
print("Sum of torch softmax elements:", np.sum(result2))

time3=time.time()
print("Time taken for torch softmax:  ", time3-time2)



# # pyrefly: ignore [missing-import]
# import numpy as np
# import math
# import torch
# import time
# import tracemalloc


# # -----------------------------
# # Manual Online Softmax
# # -----------------------------
# def safe_softmax(x):
#     x = x.copy()
#     n = len(x)

#     maxi_old = -math.inf
#     running_sum = 0.0

#     i = 0

#     while i < n:

#         j = n - i - 1

#         if i == j:

#             maxi_new = max(maxi_old, x[i])

#             running_sum = (
#                 running_sum * math.exp(maxi_old - maxi_new)
#                 + math.exp(x[i] - maxi_new)
#             )

#             maxi_old = maxi_new

#             x[i] = math.exp(x[i] - maxi_old) / running_sum

#         elif i < j:

#             maxi_new = max(maxi_old, x[i])
#             maxi_new = max(maxi_new, x[j])

#             running_sum = (
#                 running_sum * math.exp(maxi_old - maxi_new)
#                 + math.exp(x[i] - maxi_new)
#                 + math.exp(x[j] - maxi_new)
#             )

#             maxi_old = maxi_new

#         else:

#             x[i] = math.exp(x[i] - maxi_old) / running_sum
#             x[j] = math.exp(x[j] - maxi_old) / running_sum

#         i += 1

#     return x


# # -----------------------------
# # PyTorch Softmax
# # -----------------------------
# def torch_softmax(x):
#     return torch.softmax(torch.tensor(x), dim=0).numpy()


# # -----------------------------
# # Benchmark Function
# # -----------------------------
# def benchmark_softmax(x, num_runs=100):

#     print("=" * 60)
#     print(f"Input Size: {len(x)}")
#     print("=" * 60)

#     # ---------------------------------
#     # Warmup
#     # ---------------------------------
#     safe_softmax(x.copy())
#     torch_softmax(x.copy())

#     # ---------------------------------
#     # Manual Softmax Timing
#     # ---------------------------------
#     tracemalloc.start()

#     start = time.perf_counter()

#     for _ in range(num_runs):
#         result_manual = safe_softmax(x.copy())

#     end = time.perf_counter()

#     current, peak_manual = tracemalloc.get_traced_memory()

#     tracemalloc.stop()

#     manual_time = (end - start) / num_runs

#     # ---------------------------------
#     # Torch Softmax Timing
#     # ---------------------------------
#     tracemalloc.start()

#     start = time.perf_counter()

#     for _ in range(num_runs):
#         result_torch = torch_softmax(x.copy())

#     end = time.perf_counter()

#     current, peak_torch = tracemalloc.get_traced_memory()

#     tracemalloc.stop()

#     torch_time = (end - start) / num_runs

#     # ---------------------------------
#     # Accuracy Metrics
#     # ---------------------------------
#     abs_error = np.abs(result_manual - result_torch)

#     max_abs_error = np.max(abs_error)

#     mean_abs_error = np.mean(abs_error)

#     # ---------------------------------
#     # Sum-to-One Property
#     # ---------------------------------
#     manual_sum = np.sum(result_manual)

#     torch_sum = np.sum(result_torch)

#     manual_sum_error = abs(manual_sum - 1.0)

#     torch_sum_error = abs(torch_sum - 1.0)

#     # ---------------------------------
#     # NaN / Inf Checks
#     # ---------------------------------
#     manual_has_nan = np.isnan(result_manual).any()

#     manual_has_inf = np.isinf(result_manual).any()

#     torch_has_nan = np.isnan(result_torch).any()

#     torch_has_inf = np.isinf(result_torch).any()

#     # ---------------------------------
#     # Print Results
#     # ---------------------------------
#     print("\n----- PERFORMANCE -----")

#     print(f"Manual Avg Time: {manual_time:.10f} sec")
#     print(f"Torch  Avg Time: {torch_time:.10f} sec")

#     speedup = manual_time / torch_time

#     print(f"PyTorch Speedup: {speedup:.2f}x")

#     print("\n----- NUMERICAL ACCURACY -----")

#     print(f"Max Absolute Error : {max_abs_error:e}")
#     print(f"Mean Absolute Error: {mean_abs_error:e}")

#     print("\n----- SUM CHECK -----")

#     print(f"Manual Sum: {manual_sum}")
#     print(f"Torch  Sum: {torch_sum}")

#     print(f"Manual Sum Error: {manual_sum_error:e}")
#     print(f"Torch  Sum Error: {torch_sum_error:e}")

#     print("\n----- STABILITY CHECK -----")

#     print(f"Manual NaN Present : {manual_has_nan}")
#     print(f"Manual Inf Present : {manual_has_inf}")

#     print(f"Torch NaN Present  : {torch_has_nan}")
#     print(f"Torch Inf Present  : {torch_has_inf}")

#     print("\n----- MEMORY USAGE -----")

#     print(f"Manual Peak Memory: {peak_manual / 1024:.2f} KB")
#     print(f"Torch  Peak Memory: {peak_torch / 1024:.2f} KB")

#     print("\n")


# # -------------------------------------------------
# # NORMAL INPUT TEST
# # -------------------------------------------------
# x = np.random.randn(100000).astype(np.float32)

# benchmark_softmax(x)


# # -------------------------------------------------
# # LARGE POSITIVE VALUES TEST
# # -------------------------------------------------
# x_large = np.array([1000, 1001, 1002], dtype=np.float32)

# benchmark_softmax(x_large)


# # -------------------------------------------------
# # LARGE NEGATIVE VALUES TEST
# # -------------------------------------------------
# x_small = np.array([-1000, -1001, -1002], dtype=np.float32)

# benchmark_softmax(x_small)
