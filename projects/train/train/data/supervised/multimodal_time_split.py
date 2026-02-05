import torch

from train.data.supervised.supervised import SupervisedAframeDataset


class SupervisedMultiModalTimeSplitAframeDataset(SupervisedAframeDataset):
    def build_val_batches(self, background, signals):
        X_bg, X_inj, psds = super().build_val_batches(background, signals)
        X_bg = self.whitener(X_bg, psds)
        X_low_bg = self.whitener_low(X_bg, psds)
        X_high_bg = self.whitener_high(X_bg, psds)
        X_bg_fft = self.compute_frequency_domain_data(X_bg, psds)
        # whiten each view of injections
        X_low_fg = []
        X_high_fg = []
        X_fg_fft = []
        for inj in X_inj:
            inj_low = self.whitener_low(inj, psds)
            inj_high = self.whitener_high(inj, psds)
            inj = self.whitener(inj, psds)
            X_low_fg.append(inj_low)
            X_high_fg.append(inj_high)
            X_fg_fft.append(self.compute_frequency_domain_data(inj, psds))

        X_low_fg = torch.stack(X_low_fg)
        X_high_fg = torch.stack(X_high_fg)
        X_fg_fft = torch.stack(X_fg_fft)

        asds = psds**0.5
        asds *= 1e23
        asds = asds.float()

        return (X_low_bg, X_high_bg, X_bg_fft), (X_low_fg, X_high_fg, X_fg_fft)

    def compute_frequency_domain_data(self, X, psds):
        asds = psds**0.5

        freqs = torch.fft.rfftfreq(X.shape[-1], d=1 / self.hparams.sample_rate)
        num_freqs = len(freqs)

        asds = torch.nn.functional.interpolate(
            asds,
            size=(num_freqs,),
            mode="linear",
        )
        mask = torch.ones_like(freqs, dtype=torch.bool)
        if self.hparams.highpass is not None:
            mask &= freqs > self.hparams.highpass
        if self.hparams.lowpass is not None:
            mask &= freqs < self.hparams.lowpass
        asds = asds[:, :, mask]

        asds *= 1e23
        asds = asds.float()
        inv_asd = 1 / asds

        X_fft = torch.fft.rfft(X, dim=-1)
        X_fft = X_fft[:, :, mask]
        X_fft = torch.cat([X_fft.real, X_fft.imag, inv_asd], dim=1)

        return X_fft

    def inject(self, X, waveforms=None):
        X, y, psds = super().inject(X, waveforms)
        X_low = self.whitener_low(X, psds)
        X_high = self.whitener_high(X, psds)
        X_fft = self.compute_frequency_domain_data(X, psds)

        return (X_low, X_high, X_fft), y
