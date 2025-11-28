# Distributed Data Parallelism (DDP)

Distributed Data Parallel (DDP) works by replicating the model on each device, splitting the dataset into smaller shards, one per device, and training the model on each shard independently. After each forward and backward pass, gradients are synchronized across all devices to ensure consistency, before the optimizer step is performed.

In this assignment, you will use PyTorch to create a wrapper class for a machine learning model, which performs DDP training of the VGG16 model on CPUs, and inspect its scalability.

## Implement DDP

Now you'll complete an implementation of DDP!

**Task 1**: Implement the `DistributedDataParallel` class in `ddp.py`. This class serves as a wrapper for the model, enabling distributed training across multiple devices. In particular, implement the methods `broadcast_params` and `average_gradients`.

Feel free to add/initialize any state to the wrapper class you might need (or for debugging) in the `__init__` function.

*Hints*:

*1. For communicating between devices, take a look at the library `torch.distributed` (imported as `dist`).*

*2. A model's parameters are stored as `Parameters`, which can be obtained from a model model via `model.parameters()`.*

*3. Recall that a `Tensor` `t`'s accumulated gradient is stored in `t.grad`.*

**Task 2**: Complete the training loop in `train_vgg16_cifar10_ddp_worker`. This involves:

Zeroing all gradients and performing a forward pass on the model on each worker
- Calculating loss and performing the backward pass on each worker
- Updating gradients across all ranks
- Updating model weights using the accumulated gradients and optimizer

We have provided a debugging print statement that can be called as `utils.debug_print()` (we've already given several debug statements that call this method). These debug print statements can be toggled on and off with the `DEBUG_PRINT` flag in `utils.py`.

You can verify the correctness of your implementation by running the below command.

`python3 train.py ddp --num_batches 2 --num_workers 2 --learning_rate 1e-3 --batch_size 32 --check_weights --check_output`

The test will set PyTorch's random seeding to ensure deterministic training results, and compare the weights of your trained model, along with the output of it on a test batch, to that of a baseline model trained without any parallelism techniques.

## Performance Analysis

Before analyzing the performance of your DDP model, **please be cognizant that your machine may not support 4 workers** (due to its memory overhead). If this is the case, feel free to use up to 3 (or 2) workers for the below measurements. We recommend shutting down memory intensive applications (e.g. Chrome, Slack).

By default, `train.py` uses 1 CPU core per worker; you can also increase this by using the `--cores_per_worker argument`, if you have enough resources.

### Split Time of Each Worker

In distributed training, each node/worker will spend time performing computation and on communication with other nodes. Understanding how time is spent relatively between each stage is crucial for evaluating the scalability of your implementation.


**Task 3**: `train.py` will record statistics on the time spent in each stage within the training loop and save them to a file. We've provided a script which generates a graph from this stored data that breaks down the time each worker spent on each stage (communication, computation, and optimizer updates) and shows how this breakdown changes as the number of workers increase.

You can use the following commands to generate the data for the graph and plot the graph:

```
# Run DDP for 1, 2, and 4 workers
python3 train.py ddp --num_workers 1
python3 train.py ddp --num_workers 2
python3 train.py ddp --num_workers 4

# Plot the data
python3 plot.py split_time ddp=1,ddp=2,ddp=4 --output graphs/ddp_split_time.png
```
If you are not able to finish this part of the assignment, we have provided a reference graph for you to answer the question below and in your README.md.

**Question 1**: Please use your graph or the reference graph below to answer the following questions:

Your generated graph:

![Save your graph to "graphs/ddp_split_time.png"!](graphs/ddp_split_time.png)

If you could not generate the graph locally, you can use this reference:

![](ref_graphs/ref_ddp_split_time.png)

- What is the expected behavior for how computation time, optimizer update time, and communication time change as the number of workers increase?

**Expected behavior:**
- **Computation time** should remain relatively constant or slightly increase as the number of workers increases, since each worker processes the same batch size of data.
- **Communication time** should increase as the number of workers increases, because with more workers, there are more gradients to synchronize across the network using the all-reduce operation.
- **Optimizer update time** should remain relatively constant, as each worker independently updates its local copy of the model parameters.

- Does the generated graph match your expectations? If it looks different, try to analyze the reasons for the discrepancy.

The generated graph shows some expected behavior but also some deviations:
- **Computation time** does increase with more workers (from ~1.6s with 1 worker to ~10s with 4 workers), which is higher than expected. This is likely due to CPU resource contention on macOS - with 4 workers competing for CPU cores, each worker takes longer to complete its computation.
- **Communication time** increases significantly as expected (minimal with 1 worker, moderate with 2 workers, and substantial with 4 workers), which aligns with the theory.
- **Optimizer update time** also increases with more workers, particularly jumping from 2 to 4 workers. This suggests resource contention during the optimizer step as well.

The discrepancies are likely due to: (1) running on macOS without proper CPU affinity (we commented out `sched_setaffinity`), (2) resource contention among workers competing for CPU cores, and (3) the overhead of inter-process communication on a single machine rather than a distributed cluster.

- How might the relative difference between computation and communication time change if we instead ran on a system containing GPUs connected by high-bandwidth interconnects?

On a system with GPUs and high-bandwidth interconnects (e.g., NVLink or InfiniBand):
- **Computation time would decrease dramatically** because GPUs are much faster at matrix operations than CPUs, especially for deep learning workloads.
- **Communication time would decrease** due to high-bandwidth interconnects (e.g., NVLink provides 600 GB/s between GPUs), but the reduction may not be as dramatic as the computation time reduction.
- **The relative proportion of communication time would likely increase** compared to computation time. While both decrease in absolute terms, communication becomes a larger bottleneck relative to the much faster GPU computation. This is why techniques like gradient compression and asynchronous communication become important in GPU-based distributed training.

*Hint: Differences between your graph and the expected graph could be influenced by factors related to your OS, concurrently running applications, or access/use of computational resources. But feel free to comment on any factors you believe are reasonable.*

### Throughput

Throughput, when referring to training, generally refers to the number of samples a model can process per second. We calculate it by the total of number of samples the model is trained on divided by the time taken to train.

**Task 4**: Now analyze how throughput scales with the number of workers for your implementation of DDP. To generate a graph displaying this data (using the data of your previous runs for Task 1.3), run the following:

```
# Plot the data
python3 plot.py throughput ddp=1,ddp=2,ddp=4 --output graphs/ddp_throughput_comparison.png
```

**If you are not able to finish this part of the assignment, we have provided a reference graph for you to answer the question below and in your README.md.**

**Question 2**: Analyze the scalability of your implementation. Consider what the ideal case would look like (perfect scalability with no overheads); then think about how potential bottlenecks would influence performance. Does your graph match your expectations for the ideal case? Why or why not?

Your generated graph:

![Save your graph to "graphs/throughput_comparison_ddp.png"!](graphs/throughput_comparison_ddp.png)

If you could not generate the graph locally, you can use this reference

![](ref_graphs/ref_ddp_throughput_comparison.png)

**Scalability Analysis:**

In the **ideal case** with perfect scalability, throughput should scale linearly with the number of workers. If 1 worker achieves throughput T, then 2 workers should achieve 2T, and 4 workers should achieve 4T. This assumes no communication overhead, no resource contention, and perfect parallelism.

**Our implementation** shows sub-linear scaling:
- With 1 worker, we achieve baseline throughput
- With 2 workers, throughput increases but not by 2x (likely around 1.3-1.5x based on timing data)
- With 4 workers, throughput may actually decrease or show minimal improvement over 2 workers

**Reasons for discrepancy from ideal:**
1. **Communication overhead**: As workers increase, gradient synchronization takes longer, reducing effective throughput
2. **CPU resource contention**: Running on a single machine with limited CPU cores means workers compete for resources, slowing down computation
3. **Memory bandwidth limitations**: Multiple workers accessing memory simultaneously can create bottlenecks
4. **Lack of proper CPU affinity on macOS**: Without `sched_setaffinity`, the OS may not optimally schedule worker processes, leading to cache misses and context switching overhead
5. **Synchronous barriers**: All workers must wait for the slowest worker during gradient synchronization, causing idle time

The graph demonstrates that while DDP provides some parallelism benefits, achieving near-linear scalability requires specialized hardware (GPUs with high-bandwidth interconnects), proper system configuration, and larger batch sizes to amortize communication costs.

## Math time: Memory Usage and Communication in DDP

The main limitation of data parallelism is a high memory requirement, as the model is replicated on each device.

Assume we have a model with $P$ parameters. This means that we need to store in memory $P$ model parameters, $P$ gradients, and $KP$ optimizer states ($K$ represents how many variables the optimizer holds per parameter).

**Question 3**: For the data given above, determine the memory consumption when there are $W$ parallel workers. Let $S$ be the precision (in *bits*) used to store the model parameters, the gradients, and the optimizer states. Provide your answer in bytes (B); your answer should be in terms of $P$, $K$, $W$, and $S$.

**Answer:**

Each worker needs to store:
- $P$ model parameters at $S$ bits each
- $P$ gradients at $S$ bits each
- $KP$ optimizer states at $S$ bits each

Total per worker = $P \cdot S + P \cdot S + KP \cdot S = PS(2 + K)$ bits

With $W$ workers, total memory = $W \cdot PS(2 + K)$ bits

Converting to bytes (divide by 8):

$$\boxed{\frac{WPS(2 + K)}{8} \text{ bytes}}$$

**Question 4**: Now, consider a real-world scenario: suppose that we use the optimizer SGD (which stores $P$ parameters as state, i.e. just re-stores the parameters), with **8** workers, to train a model with **10 billion** parameters. We will use FP16 to store the model parameters and gradients, but use FP32 to store the optimizer states (this is referred to as [mixed-precision training](https://arxiv.org/pdf/1710.03740)). How much memory is required to run DDP with this setup? Provide your answer in gigabytes (GB).

**Answer:**

Given:
- $W = 8$ workers
- $P = 10 \times 10^9$ parameters
- $K = 1$ (SGD stores only the parameters)
- Model parameters: FP16 = 16 bits
- Gradients: FP16 = 16 bits
- Optimizer states: FP32 = 32 bits

Memory per worker:
- Model parameters: $P \times 16$ bits = $10 \times 10^9 \times 16$ bits
- Gradients: $P \times 16$ bits = $10 \times 10^9 \times 16$ bits
- Optimizer states: $P \times 32$ bits = $10 \times 10^9 \times 32$ bits

Total per worker = $10 \times 10^9 \times (16 + 16 + 32) = 10 \times 10^9 \times 64$ bits = $640 \times 10^9$ bits

Converting to bytes: $\frac{640 \times 10^9}{8} = 80 \times 10^9$ bytes = 80 GB per worker

Total memory for 8 workers = $80 \times 8 = \boxed{640 \text{ GB}}$

**Question 5**: In DDP, the workers have to communicate after each iteration in order to synchronize gradients. Suppose that we have W workers, our model has P parameters, our network bandwidth is B Gb/s (giga*bits* per second) between any pair of workers, and we use a ring all-reduce algorithm. Let $S_p$ be the precision (in *bits*) used to store the model parameters, $S_g$ be that used to store the gradients, and $S_o$ be that used to store the optimizer states. Write down an expression that captures the time (in seconds) it takes for the gradient synchronization. Your answer should be in terms of $P$, $K$, $W$, $S_p$, $S_g$, and $S_o$.

**Answer:**

For gradient synchronization in DDP with ring all-reduce:

1. Only **gradients** are communicated (not parameters or optimizer states)
2. Total data to synchronize = $P \times S_g$ bits (all gradients)
3. Ring all-reduce requires $2(W-1)$ communication steps to complete the full reduction
4. In each step, $\frac{P \times S_g}{W}$ bits are sent between neighboring workers
5. Total data transmitted = $2(W-1) \times \frac{P \times S_g}{W}$ bits

Communication time = $\frac{\text{Total data transmitted}}{\text{Bandwidth}}$

$$\boxed{T_{comm} = \frac{2(W-1) \times P \times S_g}{W \times B} \text{ seconds}}$$

Note: This simplifies to approximately $\frac{2P \times S_g}{B}$ for large $W$, showing that communication time becomes independent of the number of workers with ring all-reduce.

**Question 6**: Now let's plug in real values to the above expression. Assume that we have **8** workers, **10 billion** parameters, and we use FP16 for parameters and gradients, but FP32 to store optimizer states. Assume the network bandwidth is **100 Gb/s**. Provide your answer in seconds.

**Answer:**

Given:
- $W = 8$ workers
- $P = 10 \times 10^9$ parameters
- $S_g = 16$ bits (FP16 for gradients)
- $B = 100$ Gb/s = $100 \times 10^9$ bits/second

Using the formula from Question 5:

$$T_{comm} = \frac{2(W-1) \times P \times S_g}{W \times B}$$

$$T_{comm} = \frac{2(8-1) \times 10 \times 10^9 \times 16}{8 \times 100 \times 10^9}$$

$$T_{comm} = \frac{2 \times 7 \times 10 \times 10^9 \times 16}{8 \times 100 \times 10^9}$$

$$T_{comm} = \frac{14 \times 160 \times 10^9}{800 \times 10^9}$$

$$T_{comm} = \frac{2240}{800} = 2.8 \text{ seconds}$$

$$\boxed{T_{comm} = 2.8 \text{ seconds}}$$
    
## Assignment Installation

You can use a local python environment for this assignment. Note that the assignment requires the use of a function `os.sched_affinity`, which is not implemented for MacOS. You can comment out this function (it is called within `pin_to_core` in `utils.py`) out for the purpose of getting the computation working, but your performance results may not make sense.

1.  Install Miniconda with the instructions [here](https://docs.anaconda.com/miniconda/install/). Take note of the location where Miniconda is installed, which we will call `$PATH_TO_MINICONDA`.

2.  Shell initialization: we recommend adding the Conda initialization to your shell configuration (which may have been done during the install). To do this, run:

    ```sh
    source $PATH_TO_MINICONDA/bin/activate
    conda init --all
    ```

3.  Check that Conda is properly is initialized:

    ```sh
    conda --version # should print "24.11" or something similar
    ```

4.  We have found that *even if you modify your `.bashrc`/`.zshrc` to include the Conda initialization sequence*, Conda does not always initialize. Simply check if the Conda initialization sequence is inside your `~/.bashrc`, and if not, repeat step 2; if so, run `source ~/.bashrc.`

5.  Create a new environment for ai4103. The referenced requirements file is in the root folder of this assignment's repository:

    ```sh
    conda env create --name ai4103 python=3.12
    conda activate ai4103
    conda install pytorch torchvision -c pytorch
    pip install -r requirements.txt
    ```
CREDITS: This assignment forms a part of a project in the course [CSCI 1390](https://cs.brown.edu/courses/csci1390/), Spring 2025: Systems for Machine Learning by Deepti Raghavan at Brown University.



