package ca.uqac.ai.taxi_dt_spark;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.DecisionTreeClassifier;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Locale;

public class BenchmarkRunner {

    // =======================
    //  SCÉNARIO 1 : FRACTIONS
    //  -> target/benchmarks_frac.csv
    // =======================
    public static void runFractionScenario(Dataset<Row> prepared) {
        Dataset<Row> df = prepared.select(
                AppConfig.FEATURES_COL,
                AppConfig.MAIN_LABEL
        ).cache();

        long totalRows = df.count();
        System.out.println("Rows used (full) = " + totalRows);

        double[] fractions = {0.10, 0.20, 0.40, 0.60, 0.80};
        String outPath = "target/benchmarks_frac.csv";

        try (BufferedWriter w = Files.newBufferedWriter(
                Paths.get(outPath),
                StandardCharsets.UTF_8
        )) {
            // en-tête CSV
            w.write("fraction,rows,fit_ms\n");

            for (double frac : fractions) {
                Dataset<Row> sample = df.sample(false, frac, 1234L).cache();
                long rows = sample.count();

                long ms = timeMs(() -> {
                    // On entraîne juste pour mesurer le temps,
                    // pas besoin de garder la référence.
                    buildPipeline(10).fit(sample);
                });

                // affichage console (FR)
                System.out.printf(Locale.FRANCE,
                        "fraction=%.2f | rows=%d | fit=%d ms%n",
                        frac, rows, ms);

                // écriture CSV (US)
                w.write(String.format(Locale.US,
                        "%.2f,%d,%d%n", frac, rows, ms));
            }
        } catch (IOException e) {
            throw new RuntimeException("Erreur écriture " + outPath, e);
        }

        System.out.println();
        System.out.println("Fichier généré (fractions) : " + outPath);
        System.out.println("Trace y=fit_ms en fonction de x=rows.");
    }

    // =======================
    //  SCÉNARIO 2 : PROFONDEUR
    //  -> target/benchmarks_depth.csv
    // =======================
    public static void runDepthScenario(Dataset<Row> prepared) {
        Dataset<Row> df = prepared.select(
                AppConfig.FEATURES_COL,
                AppConfig.MAIN_LABEL
        ).cache();

        long rows = df.count();
        System.out.println("Rows used (depth scenario) = " + rows);

        int[] depths = {2, 4, 6, 8, 10, 12};
        String outPath = "target/benchmarks_depth.csv";

        try (BufferedWriter w = Files.newBufferedWriter(
                Paths.get(outPath),
                StandardCharsets.UTF_8
        )) {
            w.write("maxDepth,rows,fit_ms\n");

            for (int depth : depths) {
                long ms = timeMs(() -> {
                    // Idem : on n’a besoin que du temps de fit
                    buildPipeline(depth).fit(df);
                });

                System.out.printf(
                        "maxDepth=%d | rows=%d | fit=%d ms%n",
                        depth, rows, ms
                );

                w.write(String.format(Locale.US,
                        "%d,%d,%d%n", depth, rows, ms));
            }
        } catch (IOException e) {
            throw new RuntimeException("Erreur écriture " + outPath, e);
        }

        System.out.println();
        System.out.println("Fichier généré (profondeur) : " + outPath);
    }

    // =======================
    //  Pipeline commun
    // =======================
    private static Pipeline buildPipeline(int maxDepth) {
        DecisionTreeClassifier dt = new DecisionTreeClassifier()
                .setLabelCol(AppConfig.MAIN_LABEL)       // "label"
                .setFeaturesCol(AppConfig.FEATURES_COL)  // "features"
                .setMaxDepth(maxDepth)
                .setMaxBins(128);

        return new Pipeline().setStages(new PipelineStage[]{ dt });
    }

    @FunctionalInterface
    interface ThrowingRunnable {
        void run() throws Exception;
    }

    private static long timeMs(ThrowingRunnable r) {
        long t0 = System.nanoTime();
        try {
            r.run();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
        return (System.nanoTime() - t0) / 1_000_000L;
    }
}
