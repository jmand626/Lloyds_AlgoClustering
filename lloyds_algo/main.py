if __name__ == "__main__":
    from k_means import lloyd_algorithm  # type: ignore
else:
    from .k_means import lloyd_algorithm

import matplotlib.pyplot as plt
import numpy as np

from utils import load_dataset, problem


@problem.tag("hw4-A", start_line=1)
def main():
    """Main function of k-means problem

    Run Lloyd's Algorithm for k=10, and report 10 centers returned.

    NOTE: This code might take a while to run. For debugging purposes you might want to change:
        x_train[:10000] to x_train[:10000]. Make sure to change it back before submission!
    """
    (x_train, _), _ = load_dataset("mnist")
    # PLEASEEEEEE LETTTTTTTTTTTTTTTTT MEEEEEEEEEEEEEEEEEEE OUTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT i dont want to do this anymore
    # :(
    k = 10
    centers, errors = lloyd_algorithm(x_train, k)

    fig, axes = plt.subplots(2, 5,figsize=(14, 7))
    axes_flat = axes.flatten()

    for i in range(k):
        #Since according to the instructions must be 28 by 28
        image = centers[i].reshape(28, 28)
        plot_i = axes_flat[i]

        plot_i.imshow(image, cmap='gray')

        plot_i.set_title(f"{i}th Center")
        plot_i.axis('off')

    plt.suptitle(f"Cluster Centers (k={k})", fontsize=16)

    plt.show()



if __name__ == "__main__":
    main()
