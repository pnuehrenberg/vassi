pub(crate) mod convert;
mod error;
pub mod inner_view;
pub mod instance;
pub mod schema;
pub mod timestamped;
pub mod trajectory_view;
pub mod types;

use pyo3::prelude::*;

//  @pyi-doc:__module__:python/vassi/trajectory/__init__.pyi
//  @pyi-doc:__module__:python/vassi/trajectory/trajectory/__init__.pyi
//  @pyi-doc:__module__:python/vassi/trajectory/view/__init__.pyi
/// Add the Python classes of this crate to `m`.
pub fn register_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // `columnar_store` has a class `Schema` too, and this one gets a module of its own.
    let trajectory = PyModule::new(m.py(), "trajectory")?;
    trajectory.add_class::<schema::PyTrajectorySchema>()?;
    m.add_submodule(&trajectory)?;

    m.add_class::<types::PyTimestampTransform>()?;
    m.add_class::<instance::PyInstance>()?;
    // A parent class comes before its children.
    m.add_class::<timestamped::PyTimestampedView>()?;
    m.add_class::<timestamped::PyViewIter>()?;
    m.add_class::<timestamped::PySortedTimestampedView>()?;
    m.add_class::<trajectory_view::PyTrajectoryView>()?;
    m.add_class::<trajectory_view::PyCompleteTrajectoryView>()?;
    m.add_class::<trajectory_view::PyQuantizedTrajectoryView>()?;
    Ok(())
}
