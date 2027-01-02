from pyspark.ml.evaluation import ClusteringEvaluator


def evaluate_kmeans(predictions):

    evaluator = ClusteringEvaluator(
        featuresCol="scaled_features",
        predictionCol="cluster",
        metricName="silhouette"
    )

    return evaluator.evaluate(predictions)