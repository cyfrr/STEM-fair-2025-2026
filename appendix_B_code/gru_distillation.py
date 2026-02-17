"""
GRU model for knowledge distillation from EQSVM ensemble.

This module implements a GRU-based neural network that learns to mimic
the EQSVM ensemble's voting behavior. The GRU is trained on soft labels
(voter confidence scores) rather than hard binary labels, enabling it
to capture the ensemble's uncertainty and decision logic.

Key benefits of distillation:
- Much faster inference than running 50 mini-QSVMs
- Captures ensemble consensus in a single model
- Maintains soft probability outputs
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Any, Optional, Tuple


# =============================================================================
# CONSTANTS
# =============================================================================

DEFAULT_HIDDEN_SIZE = 64
DEFAULT_NUM_LAYERS = 2
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 0.001


# =============================================================================
# SEED UTILITY
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# GRU DISTILLATION MODEL
# =============================================================================

class GRUDistillation(nn.Module):
    """
    GRU model for knowledge distillation from EQSVM ensemble.
    
    Logic Proof:
    ------------
    Knowledge distillation trains a "student" model (GRU) to mimic a 
    "teacher" model (EQSVM ensemble). Instead of training on hard labels
    (0 or 1), the student learns from soft labels (voter confidence scores
    in range [0, 1]).
    
    Benefits:
    1. Soft labels contain more information than hard labels (uncertainty)
    2. GRU captures temporal patterns like LSTM but with fewer parameters
    3. Single forward pass vs. 50 quantum kernel evaluations
    
    Per the paper: "same architecture as the LSTM (2 layers, 64 hidden units)"
    The GRU mirrors the LSTM structure but uses GRU cells instead.
    
    Architecture:
    - Input: (batch_size, seq_len, n_features)
    - GRU: 2 layers, 64 hidden units, batch_first=True
    - FC: 64 -> 1
    - Sigmoid: output in [0, 1] to match voter confidence range
    
    Attributes:
        input_size: Number of features per timestep
        hidden_size: Number of hidden units per GRU layer (64)
        num_layers: Number of stacked GRU layers (2)
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = 0.0
    ) -> None:
        """
        Initialize the GRU distillation model.
        
        Args:
            input_size: Number of input features per timestep (6 for PCA)
            hidden_size: Number of hidden units per layer (paper: 64)
            num_layers: Number of stacked GRU layers (paper: 2)
            dropout: Dropout probability between GRU layers
        """
        super(GRUDistillation, self).__init__()
        
        self.input_size: int = input_size
        self.hidden_size: int = hidden_size
        self.num_layers: int = num_layers
        
        # GRU layer (same config as LSTM but without cell state)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Fully connected layer: hidden_size -> 1
        self.fc = nn.Linear(hidden_size, 1)
        
        # Sigmoid activation to output in [0, 1] range
        # This matches the voter confidence score range from EQSVM
        self.sigmoid = nn.Sigmoid()
    
    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the GRU distillation model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            Predicted confidence scores of shape (batch_size,) in range [0, 1]
        """
        # x shape: (batch_size, seq_len, input_size)
        batch_size = x.size(0)
        
        # GRU output shape: (batch_size, seq_len, hidden_size)
        # h_n shape: (num_layers, batch_size, hidden_size)
        gru_out, h_n = self.gru(x)
        
        # Use the final hidden state from the last layer
        # h_n[-1] shape: (batch_size, hidden_size)
        final_hidden = h_n[-1]
        
        # FC layer: (batch_size, hidden_size) -> (batch_size, 1)
        logits = self.fc(final_hidden)
        
        # Sigmoid: (batch_size, 1) -> (batch_size, 1)
        # Output represents predicted voter confidence
        confidence = self.sigmoid(logits)
        
        # Squeeze to (batch_size,)
        return confidence.squeeze(-1)
    
    def predict_proba(
        self,
        x: torch.Tensor
    ) -> np.ndarray:
        """
        Predict confidence scores (inference mode).
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            NumPy array of confidence scores of shape (batch_size,)
        """
        self.eval()
        
        # Move input to same device as model parameters
        device = next(self.parameters()).device
        x = x.to(device)
        
        with torch.no_grad():
            confidence = self.forward(x)
        return confidence.cpu().numpy()
    
    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Predict binary labels using confidence threshold.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            threshold: Decision threshold for Buy signal
            
        Returns:
            NumPy array of binary predictions of shape (batch_size,)
        """
        confidence = self.predict_proba(x)
        return (confidence >= threshold).astype(np.int32)


# =============================================================================
# KNOWLEDGE DISTILLATION TRAINING
# =============================================================================

def train_gru_distillation(
    model: GRUDistillation,
    X_train: np.ndarray,
    soft_labels: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: Optional[str] = None,
    verbose: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Train the GRU model using knowledge distillation from EQSVM soft labels.
    
    Logic Proof:
    ------------
    Knowledge distillation uses soft labels (teacher outputs) instead of 
    hard labels. For EQSVM, the soft labels are voter confidence scores
    representing the fraction of ensemble models predicting "Buy".
    
    We use MSE loss instead of BCE because:
    1. Soft labels are continuous in [0, 1], not binary
    2. MSE penalizes predictions that deviate from teacher confidence
    3. This preserves the uncertainty information from the ensemble
    
    The GRU learns to approximate: f(x) ≈ EQSVM_voter_confidence(x)
    
    Args:
        model: GRUDistillation model to train
        X_train: Training features of shape (n_samples, seq_len, n_features)
        soft_labels: EQSVM voter confidence scores of shape (n_samples,)
                     These are the "teacher" outputs to mimic
        epochs: Number of training epochs (paper: 100)
        batch_size: Batch size for training
        learning_rate: Learning rate for Adam optimizer
        device: Device to train on ('cuda' or 'cpu')
        verbose: Print progress updates
        seed: Random seed for reproducibility
        
    Returns:
        Dictionary with:
        - 'model': Trained GRUDistillation model
        - 'train_losses': List of per-epoch losses
        - 'final_loss': Final training loss
    """
    set_seed(seed)
    
    # Shape validation
    # X_train expected: (n_samples, seq_len, n_features)
    if X_train.ndim != 3:
        raise ValueError(f"X_train must be 3D, got shape {X_train.shape}")
    # soft_labels expected: (n_samples,)
    if soft_labels.ndim != 1:
        raise ValueError(f"soft_labels must be 1D, got shape {soft_labels.shape}")
    if len(X_train) != len(soft_labels):
        raise ValueError(
            f"X_train and soft_labels length mismatch: "
            f"{len(X_train)} vs {len(soft_labels)}"
        )
    
    # Validate soft labels are in [0, 1] range
    if np.any(soft_labels < 0) or np.any(soft_labels > 1):
        raise ValueError("soft_labels must be in range [0, 1]")
    
    # Setup device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device)
    model = model.to(device)
    
    # Create tensors
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(soft_labels, dtype=torch.float32)
    
    # Create DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    
    # MSE loss for soft label regression
    # This is the key difference from standard classification training
    criterion = nn.MSELoss()
    
    # Adam optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    train_losses = []
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(batch_X)
            
            # MSE loss between predicted confidence and teacher confidence
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)
        
        if verbose and (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], MSE Loss: {avg_loss:.6f}")
    
    return {
        'model': model,
        'train_losses': train_losses,
        'final_loss': train_losses[-1] if train_losses else None
    }


def create_and_train_gru_distillation(
    X_train: np.ndarray,
    soft_labels: np.ndarray,
    input_size: Optional[int] = None,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    num_layers: int = DEFAULT_NUM_LAYERS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: Optional[str] = None,
    verbose: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Convenience function to create and train a GRU distillation model.
    
    Args:
        X_train: Training features of shape (n_samples, seq_len, n_features)
        soft_labels: EQSVM voter confidence scores of shape (n_samples,)
        input_size: Number of input features (inferred from X_train if None)
        hidden_size: Number of hidden units per layer (paper: 64)
        num_layers: Number of GRU layers (paper: 2)
        epochs: Number of training epochs (paper: 100)
        batch_size: Batch size for training
        learning_rate: Learning rate for Adam optimizer
        device: Device to train on
        verbose: Print progress updates
        seed: Random seed
        
    Returns:
        Dictionary with trained model and training statistics
    """
    # Infer input_size from data if not provided
    if input_size is None:
        input_size = X_train.shape[2]  # n_features
    
    # Create model
    model = GRUDistillation(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers
    )
    
    # Train with knowledge distillation
    result = train_gru_distillation(
        model=model,
        X_train=X_train,
        soft_labels=soft_labels,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        verbose=verbose,
        seed=seed
    )
    
    return result


def distill_from_eqsvm(
    eqsvm,  # EQSVM instance
    X_train: np.ndarray,
    X_train_flat: np.ndarray,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    num_layers: int = DEFAULT_NUM_LAYERS,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: Optional[str] = None,
    verbose: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    End-to-end knowledge distillation from a fitted EQSVM.
    
    This function:
    1. Generates soft labels from EQSVM on training data
    2. Creates and trains a GRU to mimic the EQSVM
    
    Logic Proof:
    ------------
    The EQSVM produces voter confidence scores representing ensemble
    consensus. The GRU learns to approximate these scores, effectively
    "distilling" the knowledge from 50 quantum models into one neural net.
    
    Args:
        eqsvm: Fitted EQSVM instance (teacher model)
        X_train: Training features for GRU, shape (n_samples, seq_len, n_features)
        X_train_flat: Flattened training features for EQSVM, shape (n_samples, n_features)
                      This should be the last timestep of X_train
        hidden_size: GRU hidden units (paper: 64)
        num_layers: GRU layers (paper: 2)
        epochs: Training epochs (paper: 100)
        batch_size: Batch size
        learning_rate: Learning rate
        device: Training device
        verbose: Print progress
        seed: Random seed
        
    Returns:
        Dictionary with:
        - 'model': Trained GRUDistillation model
        - 'soft_labels': Voter confidence scores from EQSVM
        - 'train_losses': Training loss history
        - 'final_loss': Final training loss
    """
    if verbose:
        print("Generating soft labels from EQSVM...")
    
    # Generate soft labels (voter confidence) from teacher
    soft_labels = eqsvm.predict_proba(X_train_flat)
    
    if verbose:
        print(f"Soft labels shape: {soft_labels.shape}")
        print(f"Soft labels range: [{soft_labels.min():.3f}, {soft_labels.max():.3f}]")
        print(f"Soft labels mean: {soft_labels.mean():.3f}")
        print("\nTraining GRU student model...")
    
    # Train GRU on soft labels
    result = create_and_train_gru_distillation(
        X_train=X_train,
        soft_labels=soft_labels,
        hidden_size=hidden_size,
        num_layers=num_layers,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
        verbose=verbose,
        seed=seed
    )
    
    # Add soft labels to result
    result['soft_labels'] = soft_labels
    
    return result
