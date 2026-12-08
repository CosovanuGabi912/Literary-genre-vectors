"""Calculul vectorilor CLAP pentru text și audio."""
import numpy as np

SAMPLE_RATE = 48000
WINDOW_SECONDS = 10

CHECKPOINTS = {
    # nume: (fișier pe Hugging Face, arhitectura audio)
    "general": ("630k-audioset-best.pt", "HTSAT-tiny"),
    "muzica": ("music_audioset_epoch_15_esc_90.14.pt", "HTSAT-base"),
}


def normalize(X):
    """Aduce fiecare vector (rând) la lungimea 1."""
    X = np.asarray(X, dtype=np.float64)
    return X / np.clip(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12, None)


class ClapEncoder:
    """Învelește modelul LAION-CLAP. Încarcă manual checkpoint-ul, ca să evite incompatibilitățile
    de versiune cunoscute (cheia 'position_ids')."""

    def __init__(self, checkpoint="general", device=None):
        import torch
        import laion_clap
        from huggingface_hub import hf_hub_download

        filename, amodel = CHECKPOINTS[checkpoint]
        self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel=amodel, device=device)
        path = hf_hub_download(repo_id="lukewys/laion_clap", filename=filename)
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        state.pop("text_branch.embeddings.position_ids", None)
        missing, unexpected = self.model.model.load_state_dict(state, strict=False)
        print(f"CLAP '{checkpoint}' încărcat (chei lipsă: {len(missing)}, chei în plus: {len(unexpected)})")

    def text(self, texts, batch_size=64):
        """Vectorii normalizați pentru o listă de texte."""
        texts = list(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            padded = batch + batch if len(batch) == 1 else batch  # modelul nu acceptă un singur text
            emb = self.model.get_text_embedding(padded, use_tensor=False)
            out.append(np.asarray(emb)[: len(batch)])
        return normalize(np.vstack(out))

    def text_long(self, texts, n_words=55, batch_size=64):
        """Vectorii pentru texte mai lungi decât limita modelului (77 de tokeni): fiecare text se
        împarte în bucăți de n_words cuvinte, iar vectorul textului este media vectorilor bucăților."""
        pieces, owner = [], []
        for i, t in enumerate(texts):
            words = t.split()
            for j in range(0, max(len(words), 1), n_words):
                pieces.append(" ".join(words[j:j + n_words]))
                owner.append(i)
        E = self.text(pieces, batch_size=batch_size)
        owner = np.asarray(owner)
        return normalize(np.vstack([E[owner == i].mean(0) for i in range(len(texts))]))

    def audio(self, paths, n_windows=3, batch_size=8):
        """Vectorii normalizați pentru o listă de fișiere audio. Din fiecare melodie se iau
        n_windows ferestre de 10 secunde (la 25%, 50%, 75% din durată), iar vectorii lor se mediază."""
        import librosa

        result = []
        for path in paths:
            duration = librosa.get_duration(path=path)
            centers = np.linspace(0, duration, n_windows + 2)[1:-1]
            windows = []
            for c in centers:
                offset = max(0.0, min(c - WINDOW_SECONDS / 2, duration - WINDOW_SECONDS))
                y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, offset=offset, duration=WINDOW_SECONDS)
                y = np.pad(y, (0, max(0, SAMPLE_RATE * WINDOW_SECONDS - len(y))))[: SAMPLE_RATE * WINDOW_SECONDS]
                y = (np.clip(y, -1, 1) * 32767).astype(np.int16).astype(np.float32) / 32767  # ca în exemplul oficial
                windows.append(y)
            emb = []
            for i in range(0, len(windows), batch_size):
                emb.append(np.asarray(self.model.get_audio_embedding_from_data(x=np.stack(windows[i:i + batch_size]), use_tensor=False)))
            result.append(normalize(np.vstack(emb)).mean(0))
        return normalize(np.vstack(result))
