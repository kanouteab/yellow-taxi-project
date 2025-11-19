package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.DecisionTreeClassifier;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.ml.tuning.CrossValidator;
import org.apache.spark.ml.tuning.ParamGridBuilder;
import org.apache.spark.ml.tuning.CrossValidatorModel;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

import java.util.Locale;

public class ModelTrainer {

    public PipelineModel train(Dataset<Row> train) {

        // 1) Modèle de base
        DecisionTreeClassifier dt = new DecisionTreeClassifier()
                .setLabelCol(AppConfig.MAIN_LABEL)
                .setFeaturesCol(AppConfig.FEATURES_COL)
                .setMaxBins(512);

        // 2) Pipeline (ici, juste le DT mais prêt pour d’autres stages)
        Pipeline pipeline = new Pipeline()
                .setStages(new PipelineStage[]{ dt });

        // 3) Évaluateur (accuracy)
        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol(AppConfig.MAIN_LABEL)
                .setPredictionCol(AppConfig.PREDICTION_COL)
                .setMetricName("accuracy");

        // 4) Grille d’hyperparamètres pour la validation croisée
        var paramGrid = new ParamGridBuilder()
                .addGrid(dt.maxDepth(), new int[]{5, 10})
                .build();

        CrossValidator cv = new CrossValidator()
                .setEstimator(pipeline)
                .setEvaluator(evaluator)
                .setEstimatorParamMaps(paramGrid)
                .setNumFolds(3);

        // 5) Mesure du temps d’entraînement (fit)
        long t0 = System.nanoTime();
        CrossValidatorModel cvModel = cv.fit(train);
        long t1 = System.nanoTime();

        long elapsedMs = (t1 - t0) / 1_000_000L;
        double elapsedSec = (t1 - t0) / 1_000_000_000.0;

        System.out.printf(Locale.FRANCE,
                "Temps d’entraînement avec CrossValidator : %d ms (%.3f s)%n",
                elapsedMs, elapsedSec);

        // 6) Meilleur modèle issu de la CV
        return (PipelineModel) cvModel.bestModel();
    }

    public void evaluate(PipelineModel model, Dataset<Row> test) {
        Dataset<Row> preds = model.transform(test);

        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
                .setLabelCol(AppConfig.MAIN_LABEL)
                .setPredictionCol(AppConfig.PREDICTION_COL)
                .setMetricName("accuracy");

        double acc = evaluator.evaluate(preds);
        System.out.println("Accuracy (test) = " + acc);
    }
}
