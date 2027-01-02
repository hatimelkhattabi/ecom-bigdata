from pyspark.ml.fpm import FPGrowth


def train_fp_growth(df):

    fp = FPGrowth(
        itemsCol="items",
        minSupport=0.02,
        minConfidence=0.3
    )

    model = fp.fit(df)

    return model