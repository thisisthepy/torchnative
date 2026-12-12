// examples/android is its own Gradle build (torchnative #437), run with its own wrapper:
// ./gradlew assembleDebug. It is a consumer of the toolchain plugin and python-multiplatform,
// shaped like toolchain's usage-example. Both come from mavenLocal only (owner, 2026-12-11: no
// Maven Central publishing): `./gradlew publishToMavenLocal` in the toolchain, pypackpack and
// python-multiplatform repositories first.
pluginManagement {
    repositories {
        google {
            mavenContent {
                includeGroupAndSubgroups("androidx")
                includeGroupAndSubgroups("com.android")
                includeGroupAndSubgroups("com.google")
            }
        }
        mavenCentral()
        gradlePluginPortal()
        mavenLocal {
            content { includeGroupAndSubgroups("org.thisisthepy") }
        }
    }
}

dependencyResolutionManagement {
    repositories {
        google {
            mavenContent {
                includeGroupAndSubgroups("androidx")
                includeGroupAndSubgroups("com.android")
                includeGroupAndSubgroups("com.google")
            }
        }
        mavenCentral()
        mavenLocal {
            content { includeGroupAndSubgroups("org.thisisthepy") }
        }
    }
}

rootProject.name = "torchnative-example-android"
