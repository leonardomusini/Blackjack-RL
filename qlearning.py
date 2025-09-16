import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  
import seaborn as sns
from tqdm import tqdm


class QLEARNING_BJ():
    def __init__(self, 
                 env,
                 space_size, 
                 action_size):
        """
        Calculates optimal policy using in-policy Temporal Difference control
        Evaluates Q-value for (S,A) pairs, using one-step updates.
        """        
        # the environment
        self.env = env
        # size of system
        self.space_size = space_size # as tuple
        self.action_size = action_size
        # where to save returns
        self.Qvalues = np.zeros((*self.space_size, self.action_size))
        # training error
        self.training_error = []
    
    # -------------------   
    def single_step_update(self, s, a, r, new_s, done):
        """
        Uses a single step to update the values, using Temporal Difference for Q values.
        Uses the BEST (evaluated) action in the new state <- Q(S_new, A*) = max_A Q(S_new, A).
        """

        if done:
            deltaQ = r + 0 - self.Qvalues[(*s, a)]
        else:
            maxQ_over_actions = np.max(self.Qvalues[(*new_s,)])
            deltaQ = r + self.gamma * maxQ_over_actions - self.Qvalues[(*s,a)]
            
        self.Qvalues += self.lr_v * deltaQ
        self.total_error += abs(self.lr_v * deltaQ)

    # ---------------------
    def get_action_epsilon_greedy(self, s, eps):
        """
        Chooses action at random using an epsilon-greedy policy wrt the current Q(s,a).
        """
        ran = np.random.rand()
        
        if (ran < eps):
            # Probability is uniform for all actions
            prob_actions = np.ones(self.action_size) / self.action_size 
        
        else:
            # Finding the best Qvalue
            best_value = np.max(self.Qvalues[(*s,)])
            
            # There could be actions with equal value 
            best_actions = (self.Qvalues[(*s,)] == best_value)
            prob_actions = best_actions / np.sum(best_actions)
            
        # take one action from the array of actions with the probabilities as defined above.
        a = np.random.choice(self.action_size, p=prob_actions)
        return a 
    
    # ---------------------
    def training(self,
                 n_episodes,
                 gamma=1,
                 lr_v_0=0.01,
                 eps_0=1.0,
                 tstar=4000):
        
        # number of episodes to run
        self.n_episodes = n_episodes
        # the discount factor
        self.gamma = gamma
        # the learning rate
        self.lr_v_0 = lr_v_0
        self.lr_v = lr_v_0
        # epsilon parameter
        self.eps_0 = eps_0
        self.eps = eps_0
        # To store cumulative reward at every game
        self.performance_traj = np.zeros(self.n_episodes) 
        count = 0
        
        for i in tqdm(range(n_episodes)):
            done = False
            s, _ = self.env.reset()
            a = self.get_action_epsilon_greedy(s, self.eps)
            self.total_error = 0
            num_updates = 0
    
            while not done:
                num_updates += 1
                count += 1
                # Evolve one step
                new_s, r, truncated, terminated, _ = self.env.step(a)
                done = truncated or terminated
                # Keeps track of performance for each episode
                self.performance_traj[i] += r
                # Choose new action index
                new_a = self.get_action_epsilon_greedy(new_s, self.eps)
                # Single update with (S, A, R', S')
                self.single_step_update(s, a, r, new_s, done)
                
                if count > tstar:
                    # Update of learning rate
                    self.lr_v = self.lr_v_0/(1 + 0.003*(count - tstar)**0.75)
                    # Update of epsilon
                    self.eps = self.eps_0/(1. + 0.000005*(count - tstar)**1.05)
        
                a = new_a
                s = new_s
                
            # Average error for this episode
            avg_error = self.total_error / num_updates if num_updates > 0 else 0
            self.training_error.append(avg_error)
            
    # ---------------------        
    def evaluation(self, n_episodes):
        # number of episodes to run
        self.n_episodes = n_episodes
        self.rewards = np.zeros(self.n_episodes)
        for i in tqdm(range(n_episodes)):
            s, _ = self.env.reset()
            done = False
            while not done:
                a = self.get_action_epsilon_greedy(s, 0)
                s, r, truncated, terminated, _ = self.env.step(a)
                done = truncated or terminated
                self.rewards[i] += r
                
    # ---------------------
    def plot_training_error(self, rolling_length, ax=None):
        # Calculate the moving average of the absolute Q update error
        abs_error_moving_average = (
            np.convolve(self.training_error, np.ones(rolling_length), mode="valid")
            / rolling_length
        )
        # Generate the x-values for the plot
        plot_indexes_error = np.arange(len(abs_error_moving_average))
        # Plot the moving average of the absolute Q update error on one subplot
        if ax is None:
            ax = plt.gca()
        ax.plot(plot_indexes_error, abs_error_moving_average)
        ax.set_yscale('log')
        ax.legend()
           
    # ---------------------    
    def plot_performance(self, rolling_length, ax=None, label=None):
        # Calculate the moving average of the performance trajectory
        performance_traj_moving_average = (
            np.convolve(self.performance_traj, np.ones(rolling_length), mode="valid")
            / rolling_length
        )
        # Generate the x-values for the plot
        plot_indexes_rewards = np.arange(len(performance_traj_moving_average))
        # Plot the moving average of the episode rewards on one subplot
        if ax is None:
            ax = plt.gca()
        ax.plot(plot_indexes_rewards, performance_traj_moving_average, label=label)
        ax.legend()
        
    # ---------------------    
    def plot_evperformance(self, rolling_length, ax=None, label=None):
        # Calculate the moving average of the performance trajectory
        eval_rew_moving_average = (
            np.convolve(self.rewards, np.ones(rolling_length), mode="valid")
            / rolling_length
        )
        # Generate the x-values for the plot
        plot_indexes_rewards = np.arange(len(eval_rew_moving_average))
        # Plot the moving average of the episode rewards on one subplot
        if ax is None:
            ax = plt.gca()
        ax.plot(plot_indexes_rewards, eval_rew_moving_average, label=label)
        ax.legend()
        
    # ---------------------    
    def plot_values(self, usable_ace):
        # players count, dealers face-up card
        player_count, dealer_count = np.meshgrid(np.arange(21, 11, -1), np.arange(1, 11),)

        # Iterate over all possible states
        if usable_ace:
            # Compute the policy as the argmax over the action dimension
            values = np.max(self.Qvalues, axis=3)        
            value = np.apply_along_axis(
                lambda obs: values[(obs[0], obs[1], 1)],
                axis=2,
                arr=np.dstack([player_count, dealer_count]),
            )
        else:
            values = np.max(self.Qvalues, axis=3)
            value = np.apply_along_axis(
                lambda obs: values[(obs[0], obs[1], 0)],
                axis=2,
                arr=np.dstack([player_count, dealer_count]),
            )
            
        value_grid = player_count, dealer_count, value

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(
            player_count,
            dealer_count,
            value,
            rstride=1,
            cstride=1,
            cmap="viridis",
            edgecolor="none",
        )
        plt.xticks(range(12, 22), range(12, 22))
        plt.yticks(range(1, 11), ["A"] + list(range(2, 11)))
        ax.set_xlabel("Player sum")
        ax.set_ylabel("Dealer showing")
        ax.zaxis.set_rotate_label(False)
        ax.set_zlabel("Q-Value", fontsize=14, rotation=90)
        ax.view_init(20, 220)

        if usable_ace:
            plt.title('With Usable Ace')
            plt.savefig('QLvuat.png', dpi=300)
        else:
            plt.title('Without Usable Ace')
            plt.savefig('QLvuaf.png', dpi=300)
        plt.show()
        
    # ---------------------
    def plot_policy(self, usable_ace):
        # players count, dealers face-up card
        player_count, dealer_count = np.meshgrid(np.arange(21, 11, -1), np.arange(1, 11),)

        if usable_ace:
            # Compute the policy as the argmax over the action dimension
            policy = np.argmax(self.Qvalues, axis=3)        
            policy_grid = np.apply_along_axis(
                lambda obs: policy[(obs[0], obs[1], 1)],
                axis=2,
                arr=np.dstack([player_count, dealer_count]),)
            
        else:
            policy = np.argmax(self.Qvalues, axis=3)
            policy_grid = np.apply_along_axis(
                lambda obs: policy[(obs[0], obs[1], 0)],
                axis=2,
                arr=np.dstack([player_count, dealer_count]),)
            
        policy_grid = np.transpose(policy_grid)
        grid = sns.heatmap(policy_grid, linewidth=0, annot=True, cmap="Accent_r", cbar=False) 
        grid.set_ylabel("Player sum")
        grid.set_xlabel("Dealer showing")
        grid.set_yticklabels(range(21, 11, -1))
        grid.set_xticklabels(["A"] + list(range(2, 11)), fontsize=12)

        # add a legend
        legend_elements = [Patch(facecolor="lightgreen", edgecolor="black", label="Hit"),
                            Patch(facecolor="grey", edgecolor="black", label="Stick"),]
        grid.legend(handles=legend_elements, bbox_to_anchor=(1.3, 1))

        if usable_ace:
            plt.title('With Usable Ace')
            plt.savefig('QLpuat.png', dpi=300)
        else:
            plt.title('Without Usable Ace')
            plt.savefig('QLpuaf.png', dpi=300)
        plt.show()