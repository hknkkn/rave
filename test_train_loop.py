import gin
import torch
import rave
import os

def test_training():
    gin.add_config_file_search_path(os.path.abspath('rave'))
    gin.parse_config_file('rave/configs/transformer_ears.gin')
    
    model = rave.RAVE()
    model.train()
    
    gen_opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.decoder.parameters()), lr=1e-3)
    
    print("Testing 150 training steps...")
    for step in range(150):
        # Fake audio
        x = torch.randn(4, 1, 44100)
        gen_opt.zero_grad()
        
        # Encode
        z, x_multiband = model.encode(x, return_mb=True)
        z, reg = model.encoder.reparametrize(z)[:2]
        
        # Decode
        y = model.decoder(z)
        if model.output_mode == "pqmf":
            y_multiband = y
            y_raw = rave.model._pqmf_decode(model.pqmf, y, batch_size=x.shape[:-2], n_channels=model.n_channels)
        else:
            y_raw = y
            y_multiband = rave.model._pqmf_encode(model.pqmf, y)
        
        y_raw = y_raw[..., :x.shape[-1]]
        y_multiband = y_multiband[..., :x_multiband.shape[-1]]
        
        mb_distance = model.multiband_audio_distance(x_multiband, y_multiband)
        fb_distance = model.audio_distance(x, y_raw)
        
        loss = sum(mb_distance.values()) + sum(fb_distance.values())
        if step % 10 == 0:
            print(f"Step {step} - Loss: {loss.item():.4f} - z max: {torch.abs(z).max().item():.4f}")
        
        loss.backward()
        gen_opt.step()

if __name__ == "__main__":
    test_training()
