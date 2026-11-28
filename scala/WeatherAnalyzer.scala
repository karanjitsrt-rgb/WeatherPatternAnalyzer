import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
import org.apache.spark.ml.clustering.KMeans
import java.nio.file.{Files, Paths}
import java.nio.charset.StandardCharsets

// Weather Pattern Analyzer - Spark + Scala batch analytics
val inputPath = sys.env.getOrElse("WEATHER_INPUT", "/content/WeatherPatternAnalyzer/data/weather_data.csv")
val outputPath = sys.env.getOrElse("WEATHER_OUTPUT", "/content/WeatherPatternAnalyzer/docs/data/weather_summary.json")
val city = sys.env.getOrElse("WEATHER_CITY", "Selected location")

val raw = spark.read.option("header", "true").option("inferSchema", "true").csv(inputPath)

val weather = raw.select(
  to_date(col("date")).as("date"),
  col("temperature_2m_max").cast("double").as("temp_max"),
  col("temperature_2m_min").cast("double").as("temp_min"),
  col("precipitation_sum").cast("double").as("precipitation"),
  col("wind_speed_10m_max").cast("double").as("wind_speed")
).na.drop()

require(weather.count() >= 3, "Need at least three valid daily weather records.")

val summary = weather.agg(
  count(lit(1)).as("days"),
  round(avg("temp_max"), 2).as("avg_temp_max"),
  round(avg("temp_min"), 2).as("avg_temp_min"),
  round(sum("precipitation"), 2).as("total_precipitation"),
  round(avg("wind_speed"), 2).as("avg_wind_speed"),
  round(max("temp_max"), 2).as("highest_temp"),
  round(min("temp_min"), 2).as("lowest_temp")
).toJSON.collect().head

val monthly = weather
  .withColumn("month", date_format(col("date"), "yyyy-MM"))
  .groupBy("month")
  .agg(
    round(avg("temp_max"), 2).as("avg_temp_max"),
    round(avg("temp_min"), 2).as("avg_temp_min"),
    round(sum("precipitation"), 2).as("total_precipitation"),
    round(avg("wind_speed"), 2).as("avg_wind_speed"),
    count(lit(1)).as("days")
  )
  .orderBy("month")
  .toJSON.collect().mkString("[", ",", "]")

// Standardized features help K-Means avoid letting temperature dominate
// merely because it has a larger numeric scale than precipitation.
val assembler = new VectorAssembler()
  .setInputCols(Array("temp_max", "temp_min", "precipitation", "wind_speed"))
  .setOutputCol("raw_features")

val assembled = assembler.transform(weather.na.fill(0.0,
  Seq("temp_max", "temp_min", "precipitation", "wind_speed")))

val scaler = new StandardScaler()
  .setInputCol("raw_features")
  .setOutputCol("features")
  .setWithMean(true)
  .setWithStd(true)

val scalerModel = scaler.fit(assembled)
val scaled = scalerModel.transform(assembled)

val k = math.min(3, weather.count().toInt)
val kmeans = new KMeans()
  .setK(k)
  .setSeed(42L)
  .setFeaturesCol("features")
  .setPredictionCol("weather_cluster")

val kmeansModel = kmeans.fit(scaled)
val clustered = kmeansModel.transform(scaled)

val dailyJson = clustered
  .select(
    date_format(col("date"), "yyyy-MM-dd").as("date"),
    round(col("temp_max"), 2).as("temp_max"),
    round(col("temp_min"), 2).as("temp_min"),
    round(col("precipitation"), 2).as("precipitation"),
    round(col("wind_speed"), 2).as("wind_speed"),
    col("weather_cluster")
  )
  .orderBy("date")
  .toJSON.collect().mkString("[", ",", "]")

// Flag unusually high/low temperature or precipitation using z-scores.
// This is an exploratory statistical alert, not a formal weather warning.
val moments = weather.agg(
  avg("temp_max").as("t_mean"),
  stddev_pop("temp_max").as("t_std"),
  avg("precipitation").as("p_mean"),
  stddev_pop("precipitation").as("p_std")
).first()

val tMean = moments.getAs[Double]("t_mean")
val tStd = moments.getAs[Double]("t_std")
val pMean = moments.getAs[Double]("p_mean")
val pStd = moments.getAs[Double]("p_std")

val anomalies = weather
  .withColumn("temp_z", if (tStd > 0) (col("temp_max") - lit(tMean)) / lit(tStd) else lit(0.0))
  .withColumn("precip_z", if (pStd > 0) (col("precipitation") - lit(pMean)) / lit(pStd) else lit(0.0))
  .filter(abs(col("temp_z")) >= 2.0 || abs(col("precip_z")) >= 2.0)
  .select(
    date_format(col("date"), "yyyy-MM-dd").as("date"),
    round(col("temp_max"), 2).as("temp_max"),
    round(col("precipitation"), 2).as("precipitation"),
    round(col("temp_z"), 2).as("temperature_z_score"),
    round(col("precip_z"), 2).as("precipitation_z_score")
  )
  .orderBy(desc("date"))
  .toJSON.collect().mkString("[", ",", "]")

val safeCity = city.replace("\\", "\\\\").replace("\"", "\\\"")
val resultJson =
  s"""{"city":"$safeCity","summary":$summary,"monthly":$monthly,"daily":$dailyJson,"anomalies":$anomalies}"""

val output = Paths.get(outputPath)
Files.createDirectories(output.getParent)
Files.write(output, resultJson.getBytes(StandardCharsets.UTF_8))

println(s"Processed ${weather.count()} daily weather records.")
println(s"Dashboard data written to: $outputPath")
println("K-Means cluster count: " + k)
