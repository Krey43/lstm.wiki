#Introduction
A Recurrent Neural Networks is a network with memory. Such a network is able to work on sequences of (in theory) arbitrary length, in contrast to "vanilla" networks, which take input of a fixed size. At each point in time, a networks reads one element of input, calculates the output based on the input and it's memory state, changes the state and goes to a next step. Such networks have had huge success in recent years in tasks of speech and handwriting recognition, machine translation and more. Check out [this blog](http://karpathy.github.io/2015/05/21/rnn-effectiveness/) for more information on the way RNN work and for cool examples.  
Most of the successful RNNs are special type of networks, called Long Short Term Memory networks. The neuron of such a network is a memory cells guarded by input, output and forget gates, which control the fate of the cell. [This blog](http://colah.github.io/posts/2015-08-Understanding-LSTMs/) gives an excellent introduction to how LSTM works. Turns out that networks with this exact architecture are very good at remembering information for a long time.  
LSTM networks are not perfect tough. Learning long term dependencies is a hard task, even for such a well thought architecture. In my work I explore the difficulties of training LSTM network on tasks suggested in two papers and try to overcome these difficulties. Specifically, I provide code that implements and trains a network to solve the memory copying problem. Networks I trained achieved decent results after relatively short training process. 

#Problem to solve
The following papers suggest challenging toy problems for Recurrent Neural Networks:  
http://arxiv.org/pdf/1511.06464v2.pdf (section 5)  
http://arxiv.org/pdf/1504.00941v2.pdf (section 4)  
I picked one of them and worked on training a net with LSTM cells to solve them. The copying memory problem (section 5.1 from the first paper) is defined as follows:   
Let n be a sequence length and T be a time lag. The input is of length n + T + n. Each element of the input is form one of 10 classes, denoted by numbers from 0 to 9. The first n entries is an arbitrary sequence of numbers 2-9. After that, there are T - 1 '0's, followed by a '1'. Last n entries are '0's.
The desired output is a sequence of the same length, where n + T first elements are '0's, and last n elements is the sequence from the beginning of the input. For example, let n = 2, T = 3, for the input 5900100 the output should be 0000059.
We want the network to read the input element by element and output online. I.e. the network should output the kth entry of the output after seeing kth element of the input.

#Difficulty of the problem
This task challenges the network's ability to keep the information in memory for a long time. The net has to store the sequence in memory cells, keep it there for T time steps and output it correctly after seeing the '1' on the input. The gradient needs to be backpropagated all the way from moment in time when the outputs are generated back to the moment in time when the inputs are read.   
In the [first cited paper](http://arxiv.org/pdf/1511.06464v2.pdf) the authors tested their network with LSTM cells on sequences of length n = 10, using networks with 40 hidden LSTM cells. Their network did poorly on inputs with T = 100, the training was very slow and the model, after hundreds of thousands of training iterations was only barely outperforming the memoryless model that just outputs random numbers (consult the paper for details). For T >= 200, the model was not learning at all.

#My work
I will show that LSTM network can be quickly trained to achieve quite good results on the problem presented above with the use of curriculum. It takes ages for the network to train if it is fed with big training examples, but if we start with trivial instances and gradually increase the difficulty of the task, the net is able to learn and generalize. With this technique, I was able to train my network to almost perfectly reproduce the inputs of several elements after the lag of hundreds of time steps. In the following paragraphs I will give an overview of the network and training process, present and discuss the results and share my experience I gained throughout my work.  
I used implementation of LSTM network provided by Jan Chorowski for Neuaral Networks classes. 

#Note
By no means does the paper I qoute say that you can't solve the memory copying problem with LSTM network. They only use this problem to compare few models, including LSTM, and their goal is to have a fair comparison (so they don't use curriculum at all) and not to try any possible method to train the LSTM model on the given task. I use this paper as a source of an example of a difficult problem that can be solved with a use of an interesting technique. 

# Inputs and outputs
We represent each element of the input as 1-hot vector of lenght 10, with one '1.0' corresponding the element's class and '0.0' on the rest. The same goes for the outputs, except the network outputs the vector of 10 positive numbers that sum to 1 (we use Softmax layer to ensure that). This numbers are understood as the probabilities, where the highest one is the network's prediction. 

#Network
Therefore, our network has input layer of size 10, output layer of size 10, and one hidden layer of LSTM cells (I did not experiment with adding more hidden layers as it did not seem reasonable to me). The size of the hidden layer is adjustable, 20 neurons works well for copying sequences no longer than 7. It makes sense to increase the number of neurons for longer sequences, as the net has to remember more. 
The hidden layer uses typical LSTM cells, with forget, input and output gates (with sigmoids) and tanh as the nonlinearity. Softmax regrassion is applied at the output layer to calculate the probabilities. Cross entropy is the loss function to minimize (to be exact, the loss function is the mean of all entropies for each element of the output). I think this is the most typical setup for classification problems. 

#Weight initialization 
is not important with the use of curriculum. I use typical 1/sqrt(in_dim) for the matrices weights, 1 for forget bias and 0 for all the other biases. 

#Training 
RMSProp is used to train the network. Consult [this blog](http://www.erogol.com/comparison-sgd-vs-momentum-vs-rmsprop-vs-momentumrmsprop/) for explanation of what the idea is. Gradient clipping at the limit of 1.0 is used, which keeps the gradient in check. Decay is set to 0.9.   
Learning rate is constant. I don't use any learning scheduling, instead, whenever the net starts doing well and gets close to a local optimum, I make the problem more difficult my increasing the time lag. I tested few different constants, with 5e-3 being an example of one that worked well.   
Weight decay with a constant of 1e-6 is used for better generalization.  
Training is done in batches of size 32. Note that this means that in practice both the input and the output are 3D matrices of size sequence_length x batch_size x number_of_class, which equals (2n + T) x 32 x 10. This convention is used throughout the code.

#Curriculum
The final piece of puzzle that makes it all work. We start with short sequences AND small time lag and gradually increase both of these. In the training we use two parameters: max_n and max_T. We start with the trivial case where max_n = 1 and max_T = 2. At each training step, n and T are sampled uniformly and randomly from the ranges of [1, max_n], [1, max_T], respectively. A training batch of this size is generated and fed to the Trainer. This assures that the network does not forget the result for smaller inputs and generalizes better. When we notice that the loss is pretty small on an almost maximal test, we increase the time lag, from time to time also increasing the sequence length. 
Using curriculum on both n and T is important. The net learns much faster when both theses parameters are small and the beginning.  
One of the reasons this approach is appealing is the performance advantage. Computations on 10 times shorter sequences are 10 times faster and once networks knows how to solve small instances in can easily be trained on longer ones.  

#Experiments
There are several questions to answer before we start the training:  
1. What is maximal length of sequence we want to copy?  
2. What is the maximal time lag the net should be able to deal with?  
3. How many hidden neurons do want to have?  
4. How accurate do want the outputs to be?  
5. How much time do want to spend training?  
All these questions are connected and the goal is to find a setup that the most accurately represents the power of the network. In my approach I limit the time spent on training to see how good results can be achieved. I tested networks ability to copy sequences of size 5 and 10, in both cases I want it to able to copy the sequence over hundreds of time steps. 

#Small setup
The network with 20 hidden neurons is trained to copy sequences of length 5. The training is done for sequences of length up to 500 and we constraint the net to make no more than 200 000 training iterations. All the code with the sample results can be found in the [here](https://github.com/Krey43/lstm/blob/master/LSTM-Copy-Small.ipynb). I tried training few times and the in this example the net took quite a long time to train. I suppose, based on the few training instances that I have seen, that these results are below the average for these exact setup.  
The loss function is the average entropy for each element of the output. We start with T (time lag) = 4 and n (sequence length) = 1. Whenever we notice that the loss on the sampled training batch is below certain threshold, we increase n by 1. Our n is simply min(5, T/10). The lag and loss during the training is presented on charts below.  
![](https://github.com/Krey43/lstm/blob/master/losses_small.png)
![](https://github.com/Krey43/lstm/blob/master/lag_small.png)  
The net is excellent at predicting that is expected to output '0's until it notices a '1' in the input, therefore the average entropy will quickly drop as the lag gets longer.  
Now we test our network on sampled inputs of different lengths to see how it performs. Apart from entropy, we have a more natural way to test performance: count the average number of mispredicted digits. Recall that we trained our net on time lags up to 500. Here is the performance for inputs with time lags up to 1200.  
![](https://github.com/Krey43/lstm/blob/master/errors_small.png)  
On average it gets 4/5 digits right for T <= 500 and about 3/5 right for T of about 1000 (twice the size of the maximal training example).  
When we use this exact setup (20 neurons, same curriculum schedule etc.) but with bigger n, the net (with a bit of luck during the training) should learn to copy sequences of length 7 with similar results. If we want to copy longer sequences, a slight adjustment of the approach is necessary.

#Large setup
Let's keep the constraint of training iterations at 200 000 and increase number of neurons to 40. With these resources let's try to train the network to copy sequences of length 10. It feels like the task gets exponentially harder as the sequence to copy grows. I made slight adjustment to curriculum scheduling. From time to time I increase T, even if the the loss has not dropped to a satisfactory level yet. This way I force the network to learn on more difficult examples sooner. The net will not learn perfectly, but will at least see more different examples during the training. The notebook can be found [here](https://github.com/Krey43/lstm/blob/master/LSTM-Copy-Large.ipynb). The results of the training are presented below.  
![](https://github.com/Krey43/lstm/blob/master/losses_big.png)
![](https://github.com/Krey43/lstm/blob/master/lag_big.png)  
And the test of the network in the same fashion as previously.  
![](https://github.com/Krey43/lstm/blob/master/errors_big.png)  
The network predicts about 2/3 of the digits correctly on short sequences and a little bit more than a half of digits correctly for sequences twice as long as those used in training. This is far from perfect, but it certainly beats the strategy where you output random numbers. Although it may not seem that exciting, remember that this would not be the case without the use of curriculum, as was reported [here](http://arxiv.org/pdf/1511.06464v2.pdf). If you look closely at the generated results, you may notice that for n = 10 the net in fact remembers pretty well the first characters of the sequence and is less accurate at predicting characters at the end of the sequence, which is a natural consequence of the training procedure. 

#Discussion
What is net good at? It learn immediately that output should have '0's on the first n + T elements, followed by some numbers. It never uses '1's, as they are never present in the desired outputs. It's memory is in a sense similar to human's, as the network often know which numbers should be present in the output, but messes the order. One of it's great features is the fact that after successful training, it can solve instances of any size no bigger than the maximal learnt (so you can decrease both the n and T and it will still work). There is also a good chance that it will work for sizes bigger that those ever seen during the training. 
Not many cells are needed for the net to work well. It learns to make a good use of the memory it is provided.  
The network generalizes well for longer time lags but not so well for longer sequences to copy.
The training is not as fast as I would like it to be. Perhaps there are some methods that could improve that.

#Conclusion
The memory copying problem is indeed challenging for LSTM networks. With the use of curriculum, is can trained very quickly to copy short sequences over long time lag. Such network needs modest number of neurons and the training process is very stable, meaning you can expect that it will learn to do it in reasonable amount of time without breaking, each time you try. The outputs produced by such network can be very accurate, if enough training time is given.  
Surprisingly for me, it is not the increasing time lag that seem to cause trouble, but the increasing length of the sequence. This problem has already been reported in [this paper](http://arxiv.org/pdf/1410.5401v2.pdf) (section 4.1). Authors show that LSTM asked to copy a sequence (without additional time lag) struggles and trains very slow.  
However, the time lags seems to not be that much of barrier for the network I used, since once it start learning, it is able to generalize for very long inputs.  
All in all this work presents some limitations for LSTM and shows a way to overcome them. Although the obtained results are far from perfect, the use of curriculum makes a big differnce. I believe that with much longer training and a little bit more careful training procedure (e.g. with more subtle choice of the learning rate) LSTM network can deal with the problem of memory copying quite well.  
This has been a very fun and rewarding project and I am satisfied with the results I obtained.

 
   