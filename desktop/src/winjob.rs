//! Windows の Job Object。エンジンと、エンジンが起動する ffmpeg(カメラを掴む)をまとめて止めるために使う。
//!
//! Job Object は「プロセスの入れ物」。入れたプロセスが後から起動した子も自動で同じ入れ物に入る。
//! `KILL_ON_JOB_CLOSE` を付けると、入れ物のハンドルがすべて閉じられた時点で中のプロセスが強制終了される。
//! アプリが異常終了しても OS がハンドルを閉じるので、ffmpeg が残らない。
//!
//! Rust メモ: `OwnedHandle` は Windows のハンドルの「持ち主」。値が破棄されるときに 1 回だけ閉じるので、
//! 閉じ忘れも二重クローズも起きない。複数のスレッドへ渡すときは、持ち主ごと `Arc` で共有する。

use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::process::Child;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
    TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

pub struct JobObject(OwnedHandle);

impl JobObject {
    /// 入れ物を作り、`child` を入れる。`child` が孫を起動する前に呼ぶこと
    pub fn assign_new(child: &Child) -> io::Result<Self> {
        // 属性も名前も null = 子プロセスに引き継がれない、名前の無い Job
        let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        // ここで持ち主を作る。以降、途中で失敗して戻っても自動で閉じられる
        let job = Self(unsafe { OwnedHandle::from_raw_handle(raw) });

        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                job.0.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&info).cast(),
                std::mem::size_of_val(&info) as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { AssignProcessToJobObject(job.0.as_raw_handle(), child.as_raw_handle()) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }

    /// 中のプロセスをすべて強制終了する(空なら何も起きない)
    pub fn terminate(&self) {
        unsafe {
            TerminateJobObject(self.0.as_raw_handle(), 1);
        }
    }
}
