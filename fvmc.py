import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  
import seaborn as sns
from tqdm import tqdm


class FVMC_BJ():
    def __init__(self, 
                 env,
                 space_size, 
                 action_size):
        
        # the environment
        self.env = env
        # size of system
        self.space_size = space_size
        self.action_size = action_size
        # where to save Q-values
        self.Qvalues = np.zeros((*self.space_size, self.action_size))
        # count of visits to state-action pairs
        self.count = np.zeros((*self.space_size, self.action_size))
        # training error
        self.training_error = []  
        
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
            # Find the best Qvalue
            best_value = np.max(self.Qvalues[(*s,)])
            # There could be actions with equal value
            best_actions = (self.Qvalues[(*s,)] == best_value)
            prob_actions = best_actions / np.sum(best_actions)
            
        # take one action from the array of actions with the probabilities as defined above.
        a = np.random.choice(self.action_size, p=prob_actions)
        return a 
    
    # ---------------------
    def update_values(self, episode):
        G = 0
        total_error = 0
        num_updates = 0

        # Loop for each step of episode
        for t, (s, a, r) in reversed(list(enumerate(episode))):
            G = self.gamma * G + r
            state_action = []
            for s_a in episode[:t]:
                state_action.append((s_a[0], s_a[1]))

            # Checking if the state-action pair was already encountered
            if (s, a) not in state_action:
                self.count[(*s, a)] += 1
                old_Qvalue = self.Qvalues[(*s, a)]
                self.Qvalues[(*s, a)] += (G - old_Qvalue) / self.count[(*s, a)]
    
                # Calculate absolute error
                abs_error = abs(self.Qvalues[(*s, a)] - old_Qvalue)
                total_error += abs_error
                num_updates += 1

        # Average error for this episode
        avg_error = total_error / num_updates if num_updates > 0 else 0
        self.training_error.append(avg_error)
                
    # ---------------------        
    def training(self, 
                 n_episodes,
                 gamma,
                 eps_0,
                 tstar):
        
        # number of episodes to run
        self.n_episodes = n_episodes
        # the discount factor
        self.gamma = gamma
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
            episode = []
            
            while not done:
                count += 1
                # Evolve one step
                new_s, r, truncated, terminated, _ = self.env.step(a)
                done = truncated or terminated
                # Keeps track of performance for each episode
                self.performance_traj[i] += r
                episode.append((s, a, r))
                s = new_s
                a = self.get_action_epsilon_greedy(s, self.eps)
                
                if count > tstar:
                    # Update of epsilon
                    self.eps = self.eps_0/(1. + 0.000005*(count - tstar)**1.05)
                
            self.update_values(episode) 
    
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
        ax.plot(plot_indexes_error, abs_error_moving_average, label="Log of the absolute Q update error moving average")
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
            plt.savefig('FVMCvuat.png', dpi=300)
        else:
            plt.title('Without Usable Ace')
            plt.savefig('FVMCvuaf.png', dpi=300)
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
            plt.savefig('FVMCpuat.png', dpi=300)
        else:
            plt.title('Without Usable Ace')
            plt.savefig('FVMCpuaf.png', dpi=300)
        plt.show()