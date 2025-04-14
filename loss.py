import torch
def rank_loss(rank_values, classes):
    # batch_size = output.size(0)
    # rank_values = output[torch.arange(batch_size), classes-1]
    total_loss = 0.0
    unique_classes, counts = classes.unique(return_counts=True)
    start_idx = 0
    for cls, count in zip(unique_classes, counts):
        if count == 1:
            start_idx += count
            continue
        for i in range(start_idx, start_idx + count - 1):
            diff = rank_values[i + 1] - rank_values[i]
            loss = torch.log(torch.relu(-diff) + 1)
            total_loss += loss
        start_idx += count
    return total_loss

def negative_log_likelihood_loss(outputs, event_times, events, observation_points):
    bins = torch.tensor(observation_points).to('cuda')
    batch_size = outputs.shape[0]
    num_intervals = len(observation_points)
    event_times = torch.searchsorted(bins, event_times)
    event_intervals = torch.clamp(event_times, 1, num_intervals ).long()
    log_cumulative_hazard = torch.log(torch.cumsum(torch.exp(outputs), dim=1) + 1e-7)
    gathered_log_cumulative_hazards = log_cumulative_hazard[torch.arange(batch_size), event_intervals-1]
    rankloss=rank_loss(gathered_log_cumulative_hazards,event_intervals) #不严谨！对于censored data没排好
    uncensored_loss = gathered_log_cumulative_hazards * events

    uncensored_loss = torch.where(uncensored_loss > 0, torch.zeros_like(uncensored_loss), uncensored_loss) #允许在区间内观测概率大于1，但是超过1会导致loss为负。uncensored loss return negative
    gathered_log_cumulative_hazards_before_death = log_cumulative_hazard[torch.arange(batch_size), event_intervals-2] * events
    gathered_log_cumulative_hazards_before_death = torch.where(gathered_log_cumulative_hazards_before_death > 0, gathered_log_cumulative_hazards_before_death, torch.zeros_like(gathered_log_cumulative_hazards_before_death))#死亡前的区间不死亡,loss possitive
    censored_loss = gathered_log_cumulative_hazards * (1 - events)
    censored_loss = torch.where(censored_loss > 0, censored_loss, torch.zeros_like(censored_loss)) #大于1的是死亡，但是没死，于是logx就是观测的loss。逻辑和event=1相反。可能的bias是interval区间太大 loss possitive
    # censored_loss = torch.logsumexp(outputs, dim=1) * (1 - events)
    max_hazard=torch.max(outputs, 1).values
    loss = torch.mean(-uncensored_loss + censored_loss + gathered_log_cumulative_hazards_before_death+rankloss)
    return loss, log_cumulative_hazard,max_hazard