# Solving Blackjack-v1 with Reinforcement Learning

The goal of this project is to solve the **[Blackjack-v1](https://gymnasium.farama.org/environments/toy_text/blackjack/)** environment from [OpenAI Gymnasium](https://gymnasium.farama.org/) using various **model-free reinforcement learning algorithms**.  

**Blackjack** is a card game where the objective is to obtain a hand value as close as possible to 21 without exceeding it.  
- Each card has its numeric value (2–10), face cards count as 10, and aces can count as either 1 or 11.  
- The player competes against the dealer:  
  - If the player’s hand exceeds 21, they lose ("bust").  
  - If the dealer busts, the player wins.  
  - Otherwise, the hand closest to 21 wins.  

In the **Blackjack-v1 environment**, these rules are simplified and adapted for reinforcement learning experiments.  

## Algorithms Implemented
### Monte Carlo Methods
- Monte Carlo Exploring Starts  
- First-Visit Monte Carlo (with 𝜀-greedy policy)  

### Temporal Difference Methods
- SARSA (with 𝜀-greedy policy)  
- Q-Learning (with 𝜀-greedy policy)  

## Environment Details
- **Environment**: `Blackjack-v1` with `sab=True`  
- **State Space** (discrete):
  - Player’s current sum: up to 32  
  - Dealer’s showing card: 1–11  
  - Usable ace indicator: {0, 1}  

- **Action Space** (discrete):  
  - `0`: Stick  
  - `1`: Hit  

- **Reward Function**:  
  - Win → +1  
  - Lose → -1  
  - Draw → 0    
  - All intermediate rewards within an episode are 0.  

## Results
The project includes:  
- Training and evaluation performance comparison  
- Learned policies visualization  
- Q-value visualization  

A detailed summary of results and visualizations is available in the presentation: [RL_presentation.pdf](./RL_presentation.pdf)
