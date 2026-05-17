import gin
import torch
import rave
import os

def test_forward_pass():
    gin.add_config_file_search_path(os.path.abspath('rave'))
    gin.parse_config_file('rave/configs/transformer_ears.gin')
    
    model = rave.RAVE()
    # We set to train to see if any activations blow up
    model.train()
    
    # Fake audio
    x = torch.randn(2, 1, 44100)
    
    print("Running forward pass...")
    try:
        # get multiband
        z, x_multiband = model.encode(x, return_mb=True)
        z, reg = model.encoder.reparametrize(z)[:2]
        
        y = model.decoder(z)
        if model.output_mode == "pqmf":
            y_multiband = y
            y_raw = rave.model._pqmf_decode(model.pqmf, y, batch_size=x.shape[:-2], n_channels=model.n_channels)
        else:
            y_raw = y
            y_multiband = rave.model._pqmf_encode(model.pqmf, y)
        
        # Crop
        y_raw = y_raw[..., :x.shape[-1]]
        y_multiband = y_multiband[..., :x_multiband.shape[-1]]
        
        print("x_multiband shape:", x_multiband.shape)
        print("y_multiband shape:", y_multiband.shape)
        print("y_raw shape:", y_raw.shape)
        
        print("y_raw max:", torch.abs(y_raw).max().item())
        print("y_raw has nan:", torch.isnan(y_raw).any().item())
        
        # Compute loss
        mb_distance = model.multiband_audio_distance(x_multiband, y_multiband)
        print("Multiband distance:", sum(v.item() for k,v in mb_distance.items()))
        
        fb_distance = model.audio_distance(x, y_raw)
        print("Fullband distance:", sum(v.item() for k,v in fb_distance.items()))

    except Exception as e:
        print("Exception occurred:", str(e))

if __name__ == "__main__":
    test_forward_pass()
