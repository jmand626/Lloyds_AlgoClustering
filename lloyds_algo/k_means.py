from typing import List, Tuple

import numpy as np
from numpy import dtype

from utils import problem


@problem.tag("hw4-A")
def calculate_centers(
    data: np.ndarray, classifications: np.ndarray, num_centers: int
) -> np.ndarray:
    """
    Sub-routine of Lloyd's algorithm that calculates the centers given datapoints and their respective classifications/assignments.
    num_centers is additionally provided for speed-up purposes.

    Args:
        data (np.ndarray): Array of shape (n, d). Training data set.
        classifications (np.ndarray): Array of shape (n,) full of integers in range {0, 1, ...,  num_centers - 1}.
            Data point at index i is assigned to classifications[i].
        num_centers (int): Number of centers for reference.
            Might be usefull for pre-allocating numpy array (Faster that appending to list).

    Returns:
        np.ndarray: Array of shape (num_centers, d) containing new centers.
    """
    n, d = data.shape

    # Store sums for each cluster
    cluster_sums = np.zeros((num_centers, d), dtype=data.dtype)
    new_centers = np.zeros((num_centers, d), dtype=data.dtype)

    # Add inplace sums for each cluster
    np.add.at(cluster_sums,classifications, data)
    # So we add the values from data, given the indices in classifications which are the indices in cluster_sums in which
    # we add data

    count = np.bincount(classifications,minlength=num_centers)

    new_centers[count>0] = cluster_sums[count>0] / count[count>0, np.newaxis]
    # Now return the array of only values/clusters that are non zero, similar to in a4. However we must explicitly create the array
    return new_centers

@problem.tag("hw4-A")
def cluster_data(data: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    Sub-routine of Lloyd's algorithm that clusters datapoints to centers given datapoints and centers.

    Args:
        data (np.ndarray): Array of shape (n, d). Training data set.
        centers (np.ndarray): Array of shape (k, d). Each row is a center to which a datapoint can be clustered.

    Returns:
        np.ndarray: Array of integers of shape (n,), with each entry being in range {0, 1, 2, ..., k - 1}.
            Entry j at index i should mean that j^th center is the closest to data[i] datapoint.
    """
    # Remember that the l2 norm can be foiled (x-c)^2 = x^2 - 2xc.T + c^2
    return np.argmin((np.sum(data**2, axis=1,keepdims=True)) - 2*(data@centers.T) + (np.sum(centers**2, axis=1,keepdims=True).T), axis=1)
    # Must call keepdims in here, because otherwise there is a broadcasting error



def calculate_error(data: np.ndarray, centers: np.ndarray) -> float:
    """ This method has been implemented for you.
    
    Calculates error/objective function on a provided dataset, with trained centers.

    Args:
        data (np.ndarray): Array of shape (n, d). Dataset to evaluate centers on.
        centers (np.ndarray): Array of shape (k, d). Each row is a center to which a datapoint can be clustered.
            These should be trained on training dataset.

    Returns:
        float: Single value representing mean objective function of centers on a provided dataset.
    """
    distances = np.zeros((data.shape[0], centers.shape[0]))
    for idx, center in enumerate(centers):
        distances[:, idx] = np.sqrt(np.sum((data - center) ** 2, axis=1))
    return np.mean(np.min(distances, axis=1))


@problem.tag("hw4-A")
def lloyd_algorithm(
    data: np.ndarray, num_centers: int, epsilon: float = 10e-3
) -> Tuple[np.ndarray, List[float]]:
    """Main part of Lloyd's Algorithm.

    Args:
        data (np.ndarray): Array of shape (n, d). Training data set.
        num_centers (int): Number of centers to train/cluster around.
        epsilon (float, optional): Epsilon for stopping condition.
            Training should stop when max(abs(centers - previous_centers)) is smaller or equal to epsilon.
            Defaults to 10e-3.

    Returns:
        np.ndarray: Tuple of 2 numpy arrays:
            Element at index 0: Array of shape (num_centers, d) containing trained centers.
            Element at index 1: List of floats of length # of iterations
                containing errors at the end of each iteration of lloyd's algorithm.
                You should use the calculate_error() function that has been implemented for you.

    Note:
        - For initializing centers please use the first `num_centers` data points.
    """
    i = 0
    # Following the notes, use the first num_center poinst
    centers = data[:num_centers].copy()
    error_array = []

    while True:
        prev_centers = centers.copy()

        classifications = cluster_data(data, centers)
        # Now update centers, and check delta
        centers = calculate_centers(data, classifications, num_centers)

        error_array.append(calculate_error(data, centers))
        # Now the delta!
        delta = np.max(np.abs(centers-prev_centers))
        if delta <= epsilon:
            # Question explicitly said <= not <!!!
            break
        i += 1

    return centers, error_array
