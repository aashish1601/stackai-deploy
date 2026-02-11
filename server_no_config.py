#!/usr/bin/env python3
"""
CONFIG-FREE Federated Learning Server

You were RIGHT! Server doesn't need to know model architecture!
Just receives weights, averages them, sends back.

This server:
- ✅ NO CONFIG NEEDED!
- ✅ Works with ANY model architecture
- ✅ Clients send weights first
- ✅ Server just averages and sends back
- ✅ Saves as NumPy arrays (universal format)

Usage:
    python server_no_config.py --rounds 3 --min-clients 2
    
    # That's it! No --config needed!
"""

import flwr as fl
import numpy as np
import argparse
import os
from pathlib import Path


class ConfigFreeStrategy(fl.server.strategy.FedAvg):
    """
    Config-free strategy - doesn't need to know model architecture!
    
    Just receives NumPy arrays, averages them, sends back.
    Saves as NumPy arrays (universal format).
    """
    
    def __init__(self, alpha=0.5, num_rounds=5, model_save_path='./models', *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.alpha = alpha
        self.num_rounds = num_rounds
        self.model_save_path = model_save_path
        os.makedirs(self.model_save_path, exist_ok=True)
        
        # Don't create ANY model - just store NumPy arrays!
        self._current_parameters = None
        
        print(f"\n🚀 CONFIG-FREE SERVER INITIALIZED")
        print(f"   ✅ No config file needed!")
        print(f"   ✅ No model architecture required!")
        print(f"   ✅ Just aggregate NumPy arrays!")
        print(f"   α (blending) = {self.alpha}")
        print(f"   Rounds: {self.num_rounds}")
    
    def initialize_parameters(self, client_manager):
        """
        Don't send anything to clients!
        Clients will send their own weights first.
        """
        print("\n📭 Not sending initial parameters to clients")
        print("   Clients will load and send their own models")
        return None  # Let clients send first!
    
    def aggregate_fit(self, server_round, results, failures):
        """Pure aggregation - no model knowledge needed!"""
        
        print(f"\n{'='*70}")
        print(f"📊 ROUND {server_round}")
        print(f"   Received: {len(results)} client(s)")
        print(f"   Failures: {len(failures)}")
        
        if server_round == 1:
            print(f"   Mode: MERGE (receiving client weights)")
        else:
            print(f"   Mode: TRAIN (receiving updates)")
        
        print('='*70)
        
        if len(failures) > 0:
            print(f"⚠️  {len(failures)} client(s) failed")
            if len(results) == 0:
                print(f"❌ No successful results")
                if self._current_parameters:
                    return fl.common.ndarrays_to_parameters(self._current_parameters), {}
                else:
                    return None, {}
        
        # Get aggregated weights from FedAvg (pure math!)
        aggregated = super().aggregate_fit(server_round, results, failures)
        
        if aggregated is None:
            print(f"⚠️  No aggregation for round {server_round}")
            if self._current_parameters:
                return fl.common.ndarrays_to_parameters(self._current_parameters), {}
            else:
                return None, {}
        
        # Extract parameters (just NumPy arrays!)
        aggregated_parameters = aggregated[0] if isinstance(aggregated, tuple) else aggregated
        aggregated_ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
        
        # Print architecture info (inferred from arrays!)
        if server_round == 1:
            print(f"\n📐 Model Architecture (inferred from client weights):")
            print(f"   Number of layers: {len(aggregated_ndarrays)}")
            total_params = sum(np.prod(arr.shape) for arr in aggregated_ndarrays)
            print(f"   Total parameters: {total_params:,}")
            for i, arr in enumerate(aggregated_ndarrays):
                print(f"   Layer {i}: shape {arr.shape}")
        
        # Blend (only if we have previous parameters)
        if self._current_parameters is not None and server_round > 1:
            # Blend with previous
            print(f"\n🔀 Blending: {(1-self.alpha)*100:.0f}% server + {self.alpha*100:.0f}% clients")
            blended_weights = []
            for w_server, w_client in zip(self._current_parameters, aggregated_ndarrays):
                w_blended = (1 - self.alpha) * w_server + self.alpha * w_client
                blended_weights.append(w_blended.astype(np.float32))
            self._current_parameters = blended_weights
        else:
            # First round: Just use client weights directly
            if server_round == 1:
                print(f"\n✅ Round 1: Using aggregated client weights directly")
            self._current_parameters = aggregated_ndarrays
        
        # Save as NumPy arrays (universal format!)
        self._save_model(server_round)
        
        # Return to clients for next round
        print(f"\n📤 Sending aggregated weights back to clients for Round {server_round + 1}")
        return fl.common.ndarrays_to_parameters(self._current_parameters), {}
    
    def _save_model(self, server_round):
        """
        Save model as NumPy arrays (universal format!)
        No MODEL_CLASS needed!
        """
        try:
            print(f"\n💾 Saving model for round {server_round}...")
            
            # Save as NumPy .npz file (universal!)
            model_path = os.path.join(
                self.model_save_path, 
                f'merged_round_{server_round}.npz'
            )
            
            # Create dict of arrays
            params_dict = {f'layer_{i}': arr for i, arr in enumerate(self._current_parameters)}
            
            np.savez(model_path, **params_dict)
            print(f"   ✅ Saved: {model_path}")
            print(f"      Format: NumPy .npz (universal format)")
            print(f"      Can be loaded into ANY framework!")
            
            if server_round == self.num_rounds:
                final_path = os.path.join(
                    self.model_save_path, 
                    'merged_final.npz'
                )
                np.savez(final_path, **params_dict)
                print(f"   🏆 Final: {final_path}")
                
        except Exception as e:
            print(f"   ⚠️  Could not save: {e}")


def main():
    parser = argparse.ArgumentParser(description="Config-Free FL Server")
    parser.add_argument("--server-address", type=str, default="0.0.0.0:8080")
    parser.add_argument("--rounds", type=int, default=5,
                       help="Number of FL rounds")
    parser.add_argument("--min-clients", type=int, default=2,
                       help="Minimum clients to start")
    parser.add_argument("--alpha", type=float, default=0.5,
                       help="Blending weight")
    args = parser.parse_args()
    
    print("=" * 70)
    print("🚀 CONFIG-FREE FEDERATED LEARNING SERVER")
    print("=" * 70)
    print(f"✨ No config file needed!")
    print(f"✨ Server doesn't need to know model architecture!")
    print(f"✨ Just aggregates NumPy arrays!")
    print(f"\n🔄 Rounds: {args.rounds}")
    print(f"👥 Min clients: {args.min_clients}")
    print(f"🔀 Alpha: {args.alpha}")
    print("=" * 70)
    
    # Create strategy (no config needed!)
    strategy = ConfigFreeStrategy(
        alpha=args.alpha,
        num_rounds=args.rounds,
        min_fit_clients=args.min_clients,
        min_available_clients=args.min_clients,
    )
    
    # Start server
    print(f"\n🌐 Starting server at {args.server_address}")
    print(f"⏳ Waiting for {args.min_clients} clients...\n")
    
    fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy
    )
    
    print("\n" + "=" * 70)
    print("🎉 FEDERATED LEARNING COMPLETE!")
    print("=" * 70)
    print(f"📁 Models saved in: ./models/")
    print(f"🏆 Final model: merged_final.npz")
    print(f"\n💡 To load merged model in ANY framework:")
    print(f"   import numpy as np")
    print(f"   params = np.load('models/merged_final.npz')")
    print(f"   # Then convert to your framework (PyTorch, TF, etc.)")
    print("=" * 70)


if __name__ == "__main__":
    main()



