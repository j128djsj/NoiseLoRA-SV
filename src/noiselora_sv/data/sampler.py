import numpy as np
from torch.utils.data import Sampler


class BalancedSpeakerSampler(Sampler):
    def __init__(self, dataset, batch_size, samples_per_speaker, max_segments_per_speaker=500):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.samples_per_speaker = int(samples_per_speaker)
        self.max_segments_per_speaker = int(max_segments_per_speaker)
        self.epoch = 0
        self.utt_per_spk = dataset.utt_per_spk
        self.labels = list(self.utt_per_spk.keys())
        if self.batch_size < 2 or self.samples_per_speaker < 1 or self.max_segments_per_speaker < 1:
            raise ValueError("batch_size must be >= 2 and speaker sample counts must be positive")
        if self.batch_size % self.samples_per_speaker:
            raise ValueError("batch_size must be divisible by samples_per_speaker")
        self.speakers_per_batch = self.batch_size // self.samples_per_speaker
        self.num_batches = len(dataset) // self.batch_size
        if not self.num_batches or self.speakers_per_batch > len(self.labels):
            raise ValueError("Too few utterances or distinct speakers. Reduce training.batch_size.")

    def __iter__(self):
        rng = np.random.default_rng(self.epoch)
        # Rotate the capped utterance pool so long speaker lists are fully reachable.
        pools = {
            label: rng.permutation(indices)[: self.max_segments_per_speaker]
            for label, indices in self.utt_per_spk.items()
        }
        speakers = []
        for _ in range(self.num_batches):
            batch = []
            if len(speakers) < self.speakers_per_batch:
                remaining = set(speakers)
                speakers.extend(s for s in rng.permutation(self.labels) if s not in remaining)
                speakers.extend(rng.permutation(speakers[: len(remaining)]))
            selected = speakers[: self.speakers_per_batch]
            del speakers[: self.speakers_per_batch]
            for spk in selected:
                choices = pools[spk]
                replace = len(choices) < self.samples_per_speaker
                batch.extend(
                    rng.choice(choices, self.samples_per_speaker, replace=replace).tolist()
                )
            rng.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
